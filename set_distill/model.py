"""Tiny conditional set-valued student.

Maps (control cell latent, perturbation id, noise) -> a predicted perturbed cell latent.
A predicted SET is produced by pushing a batch of sampled control latents (each with its own
noise draw) through the net. The net predicts a RESIDUAL added to the control latent, so:

  * the identity / predict-control baseline is exactly delta = 0, and
  * a perturbation only has to model the SHIFT from control, an easier target.

Kept deliberately tiny (<0.2M params, well under the 5M budget).
"""
from __future__ import annotations
import torch
import torch.nn as nn


class SetStudent(nn.Module):
    """Per-perturbation embedding + MLP that maps (ctrl latent, pert, noise) -> residual.

    forward samples the SET: given k control latents and a pert index, draws k noise vectors
    and returns k predicted perturbed latents = ctrl + MLP([ctrl, emb(pert), noise]).
    """

    def __init__(self, n_perts: int, dim: int = 50, emb_dim: int = 32,
                 noise_dim: int = 16, hidden: int = 256):
        super().__init__()
        self.dim = dim
        self.noise_dim = noise_dim
        self.emb = nn.Embedding(n_perts, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.net = nn.Sequential(
            nn.Linear(dim + emb_dim + noise_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        # small last layer so an *untrained* student starts near predict-control
        nn.init.normal_(self.net[-1].weight, std=1e-2)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ctrl: torch.Tensor, pert_idx: int,
                noise: torch.Tensor | None = None) -> torch.Tensor:
        """Produce the predicted perturbed SET for one perturbation.

        ctrl : (k, dim) sampled control latents. pert_idx : int. noise optionally supplied
        (else drawn N(0,I)). Returns (k, dim) predicted perturbed latents.
        """
        k = ctrl.shape[0]
        if noise is None:
            noise = torch.randn(k, self.noise_dim, device=ctrl.device, dtype=ctrl.dtype)
        e = self.emb.weight[pert_idx].unsqueeze(0).expand(k, -1)
        h = torch.cat([ctrl, e, noise], dim=1)
        return ctrl + self.net(h)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class StateSetStudent(nn.Module):
    """ARCHITECTURE-MATCHED student: the TEACHER'S OWN class (StateTransitionPerturbationModel), scaled down.

    WHY (EXPERIMENTS.md 6bc). `SetStudent` above is a 3-layer MLP applied to each control cell INDEPENDENTLY
    (the "set" is only k independent noise draws). STATE is a llama transformer with `bidirectional_attention`
    across all 256 cells of a set -- it models how a POPULATION shifts, not how one cell moves. An MLP therefore
    cannot express the teacher's computation at ANY width, and can only learn a mean shift -- which is exactly
    what the flagship observed and mis-attributed to the task ("a legitimate mean-shift predictor").

    So the published "distillation fails on STATE" (-0.29) may be an ARCHITECTURE artefact, never tested. This
    student keeps the teacher's inductive bias (llama + bidirectional set attention, their released config) and
    only shrinks width/depth. Drop-in: same `forward(ctrl, pert_idx) -> (k, dim)` contract as `SetStudent`, so
    `train_student` and the eval are untouched.
    """

    def __init__(self, n_perts: int, dim: int = 2000, size: str = "s", cell_set_len: int = 256,
                 attn_dropout: float = 0.0):
        super().__init__()
        import os
        import sys
        sys.path[:0] = [os.environ.get("SCD_REPO", ".") + "/experiments"]
        from state_arch_student import build_small_state

        self.dim = dim
        self.n_perts = n_perts
        self.cell_set_len = cell_set_len
        self.pert_dim = max(n_perts, 2)
        self.batch_dim = 8
        # §genfamily attn_dropout>0 (the R-Drop arm ONLY) makes the forward STOCHASTIC per call so two passes give
        # two views; 0.0 (DEFAULT, every other arm) is byte-identical (no modules, no param change).
        self.core = build_small_state(size, gene_dim=dim, pert_dim=self.pert_dim,
                                      batch_dim=self.batch_dim, cell_set_len=cell_set_len,
                                      attn_dropout=attn_dropout)

    def forward(self, ctrl: torch.Tensor, pert_idx: int,
                pert_vec: torch.Tensor | None = None) -> torch.Tensor:
        """(k, dim) control cells -> (k, dim) predicted cells, WITH attention across all k cells.

        Uses STATE's OWN `padded=False` path (`state_transition.py:412-415`): a single variable-length cell
        sentence. This is how STATE itself does inference, and it removes two defects the audit found in the
        earlier wrap-padding version:
          * it CRASHED for k < 128 (`ctrl[:pad]` saturates, so n was not a multiple of cell_set_len) -- which
            killed exactly the `arch_from_scratch` control arm, the one that separates architecture from
            distillation;
          * the pad rows were DUPLICATES of real cells and did participate in attention (measured: they moved
            the real cells' outputs by ~10% at init), giving those cells 2x attention mass, and creating a
            train/eval mismatch (pad=0 at train, 56-112 duplicated slots at eval).
        No padding => no duplicates, no leak, no crash, any k.

        §mixup OPTIONAL SOFT CONDITIONING (default-inert). `pert_vec is None` (DEFAULT, every existing caller)
        takes the EXACT hard-one-hot path below and is BYTE-IDENTICAL. When a (pert_dim,) or (k, pert_dim) tensor
        is passed it REPLACES the one-hot as the `pert_emb`, so the student can be conditioned on a MIXED drug
        vector d_mix = lam*e_p + (1-lam)*e_q (perturbation-mixup, Zhang ICLR'18 / manifold-mixup, Verma ICML'19;
        experiments/m7 `distilled_plus_wkdf_mixup`). `pert_idx` is then ignored. The core's pert encoder is a
        linear map, so a convex-combination input is a well-defined interpolation of the two drugs' conditioning
        (the whole point of the vicinal prior). Only used at TRAIN time; inference always passes a hard one-hot.
        """
        n = ctrl.shape[0]
        if pert_vec is None:
            pert = torch.zeros(n, self.pert_dim, device=ctrl.device, dtype=ctrl.dtype)
            pert[:, pert_idx] = 1.0                          # constant one-hot, matching SetStudent at n_perts=1
        else:
            pv = pert_vec.to(device=ctrl.device, dtype=ctrl.dtype)
            pert = pv if pv.dim() == 2 else pv.unsqueeze(0).expand(n, -1)   # broadcast (pert_dim,) -> (k, pert_dim)
        batch = torch.zeros(n, self.batch_dim, device=ctrl.device, dtype=ctrl.dtype)

        out = self.core({"ctrl_cell_emb": ctrl, "pert_emb": pert, "batch": batch}, padded=False)
        y = out[0] if isinstance(out, (tuple, list)) else out
        return y.reshape(n, -1)

    def trainable_params(self) -> float:
        """Millions of TRAINABLE params. llama's `embed_tokens` (32000 x hidden) is zeroed and FROZEN by STATE
        (`tx/models/utils.py:125-126`) and never used (the model is fed inputs_embeds), so counting it inflates
        the student by 6-16M and would misstate the capacity comparison in the paper."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6


class DrugAdapterStudent(nn.Module):
    """DRUG-CONDITIONAL LOW-RANK ADAPTER student (§6gv): a shared `StateSetStudent` backbone PLUS a per-drug,
    LoRA-style low-rank correction on the OUTPUT, so effective capacity scales with #drugs while per-forward cost
    and the shared backbone stay `state_xs`-small.

    WHY THIS EXISTS (EXPERIMENTS.md §6gu). The receivability ceiling on STATE distillation is CAPACITY-bound: a
    3.13M `state_xs` student ties the linear/predict-mean baseline (~0.684 cell-eval pearson_delta on C32; teacher
    0.849) because a SINGLE shared backbone cannot hold the teacher's drug-specific structure -- the shared pert
    bottleneck squashes drug identity (the null-teacher audit measured raw per-drug teacher means only ~8%
    drug-specific, cosine 0.993 apart). Loss-reframings (residual §6gs, shape §6gt) do not add capacity and do not
    help. The fix that CAN: give each drug DEDICATED low-rank parameters.

    THE ADAPTER. For drug d the effective output map is `W_d = W_shared + B_d A_d`, realised as a residual
    correction to the shared student's predicted cells:

        z      = backbone(ctrl, d)                 # (k, dim), >= 0 (STATE's final ReLU)
        delta  = (z @ A_d) @ B_d                    # rank-r per-drug correction; A_d:(dim,r), B_d:(r,dim)
        out    = relu(z + scale * delta)            # kept >= 0 so cell-eval accepts it

    `B_d` is ZERO-INITIALISED, so at init `delta == 0` and the student's output is EXACTLY the backbone's -- the
    adapter is a byte-exact NO-OP when untrained (proved by `test_drug_adapter.py`), and `rank == 0` returns the
    plain backbone with no adapter parameters at all (the disabled fallback). The final `relu` keeps predictions
    non-negative (log1p space) for the exporter; since `z >= 0` and `delta == 0` at init, `relu(z) == z`, so the
    no-op property holds through it.

    CAPACITY ACCOUNTING (report honestly). Total trainable params GROW with #drugs: backbone + n_perts * 2 * r *
    dim. But only ONE drug's adapter (2*r*dim params) participates in any single forward, so the PER-FORWARD cost
    stays ~`state_xs`. The point is drug-LOCAL capacity, not just more parameters -- `active_params()` reports the
    per-forward figure, `trainable_params()` the total (compare against `state_s` 5.22M / `state_m` 15.70M so the
    capacity comparison is fair). Drop-in: same `forward(ctrl, pert_idx) -> (k, dim)` contract as `StateSetStudent`,
    so `train_multidrug_matched` and the eval are untouched.
    """

    def __init__(self, n_perts: int, dim: int = 2000, size: str = "xs", rank: int = 4,
                 cell_set_len: int = 256, alpha: float | None = None):
        super().__init__()
        self.backbone = StateSetStudent(n_perts=n_perts, dim=dim, size=size, cell_set_len=cell_set_len)
        self.dim = dim
        self.n_perts = n_perts
        self.rank = int(rank)
        # LoRA-style per-drug output adapter. A projects the shared output down (dim->r), B lifts it back (r->dim).
        # A ~ N(0, 1/dim) (standard LoRA down-projection init); B = 0 so the adapter starts as an exact no-op.
        self.A = nn.Parameter(torch.empty(n_perts, dim, self.rank).normal_(0.0, 1.0 / (dim ** 0.5)))
        self.B = nn.Parameter(torch.zeros(n_perts, self.rank, dim))
        # LoRA scaling: alpha/r if alpha given (the usual convention), else 1.0 (B=0 makes init identical either way).
        self.scale = 1.0 if alpha is None else float(alpha) / self.rank

    def forward(self, ctrl: torch.Tensor, pert_idx: int) -> torch.Tensor:
        """(k, dim) control cells -> (k, dim) predicted cells: the shared backbone plus drug `pert_idx`'s low-rank
        correction. Non-negative (final relu), and EXACTLY the backbone output when the adapter is untrained."""
        z = self.backbone(ctrl, pert_idx)                       # (k, dim), >= 0
        delta = (z @ self.A[pert_idx]) @ self.B[pert_idx]       # (k, dim) rank-r per-drug correction
        return torch.relu(z + self.scale * delta)

    def trainable_params(self) -> float:
        """Millions of TOTAL trainable params (backbone + ALL per-drug adapters). This GROWS with #drugs -- report
        it honestly against state_s/state_m; the drug-local point is `active_params`, not this number."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6

    def active_params(self) -> float:
        """Millions of params touched in ONE forward: the whole backbone + exactly ONE drug's adapter (2*r*dim).
        This is the deployment-relevant cost and stays ~state_xs-small regardless of #drugs."""
        return (self.backbone.trainable_params() * 1e6 + 2 * self.rank * self.dim) / 1e6
