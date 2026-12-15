"""ARCHITECTURE-MATCHED student: distil STATE into a SMALLER STATE, not into an MLP.

THE HOLE THIS CLOSES (EXPERIMENTS.md 6bc/6bd). The flagship distillation reports:

    STATE teacher            +0.385      transformer over CELL SETS (cell_set_len=256, 12 heads, ~250M params)
    cross-context-mean base  -0.166
    off-policy MSE-distill   -0.29       <- the student
    from-scratch student     -0.73

and concludes distillation "fails". But the student is a **plain MLP that maps ONE control cell to ONE perturbed
cell**. STATE is a **transformer that attends ACROSS 256 cells jointly** -- it models how a *population* shifts,
not how a single cell moves. The MLP is therefore not merely 108x smaller; it is **structurally incapable of the
computation the teacher performs**, and no amount of widening an MLP recovers set-level attention.

So "distillation fails on STATE" may be an **architecture mismatch**, not a distillation result at all. That is
a claim we have never tested, and it is the leading explanation -- ahead of capacity (which the h x steps sweep
tests separately) and ahead of sample size (which m5's own N* study already tested and could not confirm).

THE FIX, using THEIR EXACT CODE. `StateTransitionPerturbationModel` is fully configurable, so the student is
**the teacher's own class, instantiated smaller** -- same set attention, same pert-encoder, same forward, fewer
parameters. Nothing is re-implemented.

    teacher : hidden_dim=768, n_heads=12, 1 enc + 1 dec  (the released zeroshot checkpoint)
    student : hidden_dim in {128, 192, 256}, n_heads=4   -- same architecture, 10-40x fewer params

ARMS (each at 3 seeds, all trained on the SAME teacher-generated cells with the SAME budget):
    mlp_distill        -- the current student (control: reproduces the published -0.29)
    arch_distill       -- small STATE, distilled from the teacher's predicted cells
    arch_from_scratch  -- small STATE, trained on REAL cells (no teacher) -- isolates architecture from teacher
    (the from-scratch arm is essential: if small-STATE beats the MLP *without* a teacher, the gain is the
     ARCHITECTURE, not the distillation, and we must say so.)

PREDICTIONS, pre-registered:
  arch_distill >> mlp_distill  => the negative was an ARCHITECTURE artefact. "Distillation fails on STATE" dies,
                                  and the honest headline becomes: *distillation works, but only into a student
                                  that shares the teacher's inductive bias* -- a far more useful claim.
  arch_distill ~ mlp_distill   => the negative survives a matched architecture, a 14x capacity sweep and a 16x
                                  budget sweep. THEN it is a real, defensible result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_SRC = os.environ.get("SCD_REPO", ".") + "/repos/state/src"
sys.path[:0] = [HERE, STATE_SRC]


# THE TEACHER'S RELEASED CONFIG (config.yaml of the zeroshot checkpoint). We SCALE THIS DOWN rather than
# inventing an architecture, so the student differs from the teacher in SIZE ONLY.
#   backbone = llama, bidirectional_attention=True (this is the SET ATTENTION across 256 cells),
#   hidden 768 / intermediate 3072 / 8 layers / 12 heads / head_dim 64, max_position_embeddings = cell_set_len.
# The current MLP student has NONE of this: no attention, no set structure, 2 layers.
TEACHER_BACKBONE = dict(bidirectional_attention=True, max_position_embeddings=256, hidden_size=768,
                        intermediate_size=3072, num_hidden_layers=8, num_attention_heads=12,
                        num_key_value_heads=12, head_dim=64, use_cache=False, attention_dropout=0.0,
                        hidden_dropout=0.0, layer_norm_eps=1e-06, pad_token_id=0, bos_token_id=1,
                        eos_token_id=2, tie_word_embeddings=False, rotary_dim=0,
                        use_rotary_embeddings=False)

# Student sizes. At each parameter budget we keep the TEACHER'S architecture (llama + bidirectional set
# attention + depth) and shrink width/depth proportionally -- i.e. the strongest architecture available at that
# size, which is the whole point. head_dim is held at 64 (the teacher's) so heads scale with width.
STUDENT_SIZES = {
    "xs": dict(hidden_size=192, intermediate_size=768,  num_hidden_layers=4, num_attention_heads=3),
    "s":  dict(hidden_size=256, intermediate_size=1024, num_hidden_layers=4, num_attention_heads=4),
    "m":  dict(hidden_size=384, intermediate_size=1536, num_hidden_layers=6, num_attention_heads=6),
    "l":  dict(hidden_size=512, intermediate_size=2048, num_hidden_layers=8, num_attention_heads=8),
}


def build_small_state(size: str, gene_dim: int, pert_dim: int, batch_dim: int, cell_set_len: int,
                      predict_residual: bool = True, attn_dropout: float = 0.0):
    """The TEACHER'S OWN CLASS + the TEACHER'S OWN CONFIG, scaled down. Nothing is re-implemented.

    `predict_residual` (DEFAULT True, byte-identical to every prior caller / StateSetStudent) selects STATE's
    residual-to-basal output. The velocity-distillation student (`set_distill/flow.VelocityStudent`, §6gj) passes
    `predict_residual=False` so the core emits a RAW projection it can read as a velocity vector (a residual sum
    to the control would bias the field toward zero-delta); that student ALSO replaces the count-space `relu`
    (state_transition.py:516) with Identity so the velocity may be negative. Neither touches param count, so the
    capacity comparison to the energy-KD state_xs student stays fair.

    `attn_dropout` (DEFAULT 0.0, byte-identical to every prior caller) sets the llama backbone's attention AND
    hidden dropout. It is 0.0 for every student EXCEPT the §genfamily R-Drop arm, which needs a per-forward
    stochasticity source (STATE's default forward is deterministic) so its two forward passes give two views; the
    dropout is applied via SDPA at TRAIN time only (eval forwards run under model.eval(), dropout off). Dropout
    changes NO parameters and adds NO modules, so `attn_dropout == 0.0` leaves init + the forward byte-identical.
    """
    from state.tx.models.state_transition import StateTransitionPerturbationModel

    bk = dict(TEACHER_BACKBONE)
    if size != "teacher":
        bk.update(STUDENT_SIZES[size])
    bk["num_key_value_heads"] = bk["num_attention_heads"]
    bk["max_position_embeddings"] = cell_set_len
    bk["attention_dropout"] = float(attn_dropout)
    bk["hidden_dropout"] = float(attn_dropout)

    return StateTransitionPerturbationModel(
        input_dim=gene_dim,
        hidden_dim=bk["hidden_size"],
        output_dim=gene_dim,
        pert_dim=pert_dim,
        batch_dim=batch_dim,
        cell_set_len=cell_set_len,
        transformer_backbone_key="llama",        # THEIRS (not GPT2 -- the default would be a different model)
        transformer_backbone_kwargs=bk,          # required: their __init__ writes n_positions into this dict
        output_space="gene",
        distributional_loss="energy",
        blur=0.05,
        predict_residual=predict_residual,
        softplus=True,
        n_encoder_layers=1,
        n_decoder_layers=1,
        # kwargs their __init__ reads directly out of the training config (not defaulted):
        embed_key=None,          # gene space (the released zeroshot ckpt is X_hvg -> output_space="gene")
        gene_dim=gene_dim,
        hvg_dim=gene_dim,
        loss="energy",
        confidence_token=False,
        batch_encoder=False,
        use_batch_token=False,
        nb_decoder=False,
        mask_attn=False,
        use_effect_gating_token=False,
        transformer_decoder=False,
        finetune_vci_decoder=False,
        residual_decoder=False,
        freeze_pert_backbone=False,
        lora=dict(enable=False),
    )


def n_params(m) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="s", choices=["xs", "s", "m", "l", "teacher"])
    ap.add_argument("--cell_set_len", type=int, default=256)
    ap.add_argument("--gene_dim", type=int, default=2000)
    ap.add_argument("--pert_dim", type=int, default=1138)
    ap.add_argument("--batch_dim", type=int, default=8)
    ap.add_argument("--probe_only", action="store_true",
                    help="just instantiate and report params -- proves the class accepts our config before any "
                         "GPU time is spent")
    args = ap.parse_args()

    import torch

    m = build_small_state(args.size, args.gene_dim, args.pert_dim, args.batch_dim, args.cell_set_len)
    cfg = STUDENT_SIZES.get(args.size, TEACHER_BACKBONE)
    print(f"[student] size={args.size}: hidden={cfg['hidden_size']} layers={cfg['num_hidden_layers']} "
          f"heads={cfg['num_attention_heads']} (llama, BIDIRECTIONAL set attention over {args.cell_set_len} cells)")
    print(f"[student] params = {n_params(m):.1f}M   (teacher: hidden=768 heads=12, 8 layers, 108.7M params [released ST-HVG-Tahoe ckpt])")
    print(f"[student] SAME class as the teacher => SAME set attention over {args.cell_set_len} cells.")
    print(f"[student] the current MLP student has ~2.3M params and NO set attention at all.")

    # a forward pass on the batch dict STATE actually consumes -- proves the shrunken model is runnable
    B, S = 2, args.cell_set_len
    batch = {
        "ctrl_cell_emb": torch.randn(B * S, args.gene_dim),
        "pert_emb": torch.randn(B * S, args.pert_dim),
        "batch": torch.randn(B * S, args.batch_dim),
    }
    m.eval()
    with torch.no_grad():
        out = m(batch)
    y = out[0] if isinstance(out, (tuple, list)) else out
    print(f"[student] forward OK -> {tuple(y.shape)} (expected ~({B*S}, {args.gene_dim}))")
    if args.probe_only:
        return


if __name__ == "__main__":
    main()
