"""Load the RELEASED STATE fewshot teacher and extract its hidden FEATURE (FitNets `_token_features`).

WHY THIS EXISTS (§6gz-featalign). The feature-layer-alignment arm (`distilled_featalign`,
`m7_fewshot_distill.py --feat_gamma`) matches the STUDENT's backbone hidden state to the TEACHER's
CORRESPONDING backbone hidden state -- the classic FitNets "hint". The teacher's predicted *cells* are
already on disk (the sim `.h5ad`), but its per-cell 768-d hidden feature `res_pred` (== the model's
`self._token_features`, `state_transition.py:508`) is NOT, so we run the frozen teacher live to read it.

WHAT MAKES THIS TRACTABLE + CORRECT. The fewshot config (`config.yaml`) is `pert_rep: onehot`,
`batch_encoder: false`, `use_batch_token: false`, so the teacher consumes ONLY (a 1138-d pert one-hot,
the 2000-d control cells); the plate/cell-type inputs are ignored by the model. So the exact same
`(ctrl, pert)` batch handed to the STUDENT can be handed to the TEACHER, and both produce their backbone
`last_hidden_state` over the IDENTICAL cell set (bidirectional set attention over the same sentence) --
i.e. the two features are the SAME representation at the SAME layer, not a mismatched pairing. The loader
reproduces the released sim mean-delta as an end-to-end encoding check (`validate_reproduces_sim`).

LEAK-SAFETY is the caller's job: `teacher_pert_index` is built for TRAIN perts only, so the feature is
only ever read for a train pert conditioned on shared control cells -- never a held-out pert's cells.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.join(HERE, "..", "experiments")
_REPO = os.path.join(HERE, "..")
sys.path[:0] = [_REPO]
import labkit  # noqa: E402  the shared node-path resolver (no duplicated SSD roots -- §feedback_output_paths)

# The RELEASED fewshot teacher (Arc cell-eval pearson_delta 0.9195; §6ea). SSD, node-resolved via labkit.
FEWSHOT_ROOT = "arc_state_se/st_hvg_tahoe/fewshot/state_generalization_X_hvg"
TEACHER_GENE_DIM = 2000                                     # X_hvg
TEACHER_PERT_DIM = 1138                                     # one-hot perts in the fewshot training map
TEACHER_HIDDEN = 768                                        # backbone hidden_dim (the FitNets feature width)


def load_fewshot_teacher(device: str = "cuda", ckpt: str | None = None):
    """Instantiate the teacher's OWN class at its released 768/8L config and load `best.ckpt` weights.

    Returns a FROZEN, `eval()`-mode `StateTransitionPerturbationModel`. Reuses `state_arch_student.
    build_small_state("teacher", ...)` so the architecture is defined in exactly ONE place (no duplicated
    config). `torch.load(map_location="cpu")` then `.to(device)` -- the §ckpt-load-nfs recipe (a direct
    `map_location="cuda"` stalls on NFS). `strict=False`: the ckpt carries an unused `gene_decoder` (the
    gene-space path uses `project_out`), which our instantiation omits; we assert the LOAD-BEARING tensors
    (pert_encoder, basal_encoder, project_out, transformer_backbone) are all present."""
    sys.path[:0] = [_EXP]
    from state_arch_student import build_small_state

    ssd = labkit.ssd_root()
    ckpt = ckpt or os.path.join(ssd, FEWSHOT_ROOT, "checkpoints", "best.ckpt")
    model = build_small_state("teacher", gene_dim=TEACHER_GENE_DIM, pert_dim=TEACHER_PERT_DIM,
                              batch_dim=8, cell_set_len=256, predict_residual=True)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = blob.get("state_dict", blob)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # The tensors the forward + feature actually depend on MUST have loaded (a silent miss would give a
    # randomly-initialised feature and fabricate the whole arm). gene_decoder.* is the only thing we skip.
    need = ("pert_encoder", "basal_encoder", "project_out", "transformer_backbone")
    still_missing = [k for k in missing if any(k.startswith(n) for n in need)]
    if still_missing:
        raise RuntimeError(f"teacher ckpt did not populate load-bearing weights: {still_missing[:4]}")
    unexpected_core = [k for k in unexpected if any(k.startswith(n) for n in need)]
    if unexpected_core:
        raise RuntimeError(f"teacher ckpt has unmatched core keys (arch mismatch): {unexpected_core[:4]}")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_pert_index(ckpt_root: str | None = None) -> dict:
    """The fewshot training map {drugname_drugconc: teacher one-hot index (0..1137)}. Keys are the SAME
    `drugname_drugconc` strings the sim and m7 use, so a student pert name maps straight to its teacher slot."""
    ssd = labkit.ssd_root()
    root = ckpt_root or os.path.join(ssd, FEWSHOT_ROOT)
    raw = torch.load(os.path.join(root, "pert_onehot_map.pt"), map_location="cpu", weights_only=False)
    out = {}
    for k, v in raw.items():
        vec = v.numpy() if torch.is_tensor(v) else np.asarray(v)
        out[str(k)] = int(vec.argmax())
    return out


@torch.no_grad()
def teacher_features(model, ctrl: torch.Tensor, teacher_pert_idx: int) -> torch.Tensor:
    """The teacher's backbone hidden feature `res_pred` (== `_token_features`) for control set `ctrl`
    conditioned on drug `teacher_pert_idx`, as a `(k, 768)` no-grad tensor.

    `ctrl` : `(k, 2000)` control cells (the SAME batch fed to the student this step). We build the teacher's
    one-hot pert input over `TEACHER_PERT_DIM` and an (ignored, batch_encoder=false) zero batch vector, run
    the model's own `padded=False` single-sentence path (identical to `StateSetStudent.forward`), and read
    `model._token_features` -- the backbone `last_hidden_state` BEFORE the linear `project_out` decoder, so
    it is the same representation, at the same layer, as the student's `core._token_features`. The
    `@torch.no_grad()` decorator is the load-bearing guard: it makes the returned feature a FIXED FitNets target
    (no grad path back into the teacher) AND stops a graph being built through the 108M teacher (memory).
    Removing it lets a grad-carrying `ctrl` yield a grad-carrying feature -- caught by the semantics test."""
    k = ctrl.shape[0]
    pert = torch.zeros(k, TEACHER_PERT_DIM, device=ctrl.device, dtype=ctrl.dtype)
    pert[:, teacher_pert_idx] = 1.0
    batch = torch.zeros(k, 8, device=ctrl.device, dtype=ctrl.dtype)
    model({"ctrl_cell_emb": ctrl, "pert_emb": pert, "batch": batch}, padded=False)
    return model._token_features.reshape(k, TEACHER_HIDDEN)


@torch.no_grad()
def teacher_output(model, ctrl: torch.Tensor, teacher_pert_idx: int) -> torch.Tensor:
    """The teacher's predicted CELLS `(k, 2000)` for `ctrl` under drug `teacher_pert_idx` (the decoded
    output, `relu(project_out(res_pred + basal))`). Used only by `validate_reproduces_sim` as the
    end-to-end encoding check; training reads `teacher_features`, not this."""
    k = ctrl.shape[0]
    pert = torch.zeros(k, TEACHER_PERT_DIM, device=ctrl.device, dtype=ctrl.dtype)
    pert[:, teacher_pert_idx] = 1.0
    batch = torch.zeros(k, 8, device=ctrl.device, dtype=ctrl.dtype)
    out = model({"ctrl_cell_emb": ctrl, "pert_emb": pert, "batch": batch}, padded=False)
    y = out[0] if isinstance(out, (tuple, list)) else out
    return y.reshape(k, -1).detach()


def validate_reproduces_sim(model, pert_index: dict, ctrl_np: np.ndarray, sim_delta: dict,
                            perts: list, device: str, gene_sel=None, min_corr: float = 0.85) -> float:
    """END-TO-END CORRECTNESS GATE for the teacher forward + pert encoding. For each pert in `perts`, run
    the teacher on the SAME control block `ctrl_np` and compare its predicted mean-delta (pred.mean -
    ctrl.mean) to the released sim's mean-delta `sim_delta[p]` by across-gene Pearson. A high mean corr
    proves the one-hot index and forward path are the teacher that produced the sim; a low corr means the
    encoding is wrong and the extracted feature would be garbage -- so the caller RAISES on failure rather
    than training on a mis-encoded feature. Returns the mean corr over the checked perts.

    `gene_sel` (optional): the m7 HVG selection applied to the teacher OUTPUT so pred and sim live in the
    same gene coordinates (the teacher runs in full 2000-d; the sim/`sim_delta` are already in the m7
    `gsel` order). `ctrl_np` is full-2000-d control cells."""
    ctrl = torch.as_tensor(ctrl_np, dtype=torch.float32, device=device)
    corrs = []
    for p in perts:
        if p not in pert_index or p not in sim_delta:
            continue
        out = teacher_output(model, ctrl, pert_index[p]).cpu().numpy()   # (k, 2000)
        if gene_sel is not None:
            out = out[:, gene_sel]
        d = out.mean(0) - ctrl_np[:, gene_sel if gene_sel is not None else slice(None)].mean(0)
        s = np.asarray(sim_delta[p])
        dc, sc = d - d.mean(), s - s.mean()
        denom = np.linalg.norm(dc) * np.linalg.norm(sc) + 1e-12
        corrs.append(float((dc * sc).sum() / denom))
    if not corrs:
        raise RuntimeError("validate_reproduces_sim: no pert had both a teacher slot and a sim delta")
    mean_corr = float(np.mean(corrs))
    if mean_corr < min_corr:
        raise RuntimeError(f"teacher forward does NOT reproduce the sim (mean across-gene corr "
                           f"{mean_corr:.3f} < {min_corr}); the pert encoding or forward path is wrong -- "
                           f"refusing to extract a mis-encoded feature.")
    return mean_corr
