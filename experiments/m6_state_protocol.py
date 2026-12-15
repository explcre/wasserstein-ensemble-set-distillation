"""M6 -- STATE'S OWN PROTOCOL: one drug-conditioned student, evaluated ZERO-SHOT on a held-out CELL LINE.

WHY M5 WAS NOT ENOUGH (the honest audit, EXPERIMENTS.md 6cs).
M5 fits a SEPARATE student per drug and tests it on held-out cells OF THAT SAME DRUG. That is a legitimate
DATA-EFFICIENCY question ("how many real cells does the FM's zero-shot prediction replace?") and its numbers are
internally sound. But it has two limits, and they are ours:
  1. 94 independent tiny models, none learning any cross-drug structure -- whereas STATE is ONE drug-conditioned
     model. The student was architecturally unlike the teacher we were distilling. (And m5's one-hot is a
     CONSTANT: pert_dim = max(n_perts,2) with pert_idx always 0, so the conditioning was inert.)
  2. The student NEVER has to generalise to an unseen cell line -- which is precisely where a foundation model's
     value lives, and precisely what STATE's benchmark measures. We were measuring the FM in the one regime
     where its principal asset is irrelevant BY CONSTRUCTION.

WHAT M6 DOES INSTEAD -- this is STATE's protocol, and it produces a model someone could actually USE.

  ONE student, conditioned on the drug (a real one-hot over all D drugs, exactly as STATE conditions:
  `pert_onehot_map.pt` is 1,138 entries each with a single nonzero -- no chemistry, so the drug embedding is
  learned, and it is SHARED across cell lines. That sharing is what makes zero-shot transfer to a new line
  possible at all).

  Two modes:

  --mode crossline   THE GENERALISATION TEST. Mirrors `[zeroshot] "tahoe.C32" = "test"`.
      train on the TRAINING cell lines (PANC-1, Hs 766T, HOP62, HepG2/C3A), predict the HELD-OUT line C32,
      which the student has NEVER seen. Arms:
        distilled      : supervised by STATE's PREDICTED cells for the TRAINING lines (the teacher can label
                         unlimited data cheaply -- that is the whole distillation value proposition).
                         ZERO real perturbed cells of the test line.
        realtrain      : THE TEACHER-FREE BAR. The same student on the REAL cells of the same TRAINING lines --
                         same lines, same drugs, same cloud structure, only the LABELS are real instead of
                         predicted. Also zero real perturbed cells of the test line. If this matches
                         `distilled`, the teacher's labels bought nothing (6ce doctrine: a gain with no
                         teacher-free bar next to it is not a gain).
        fromscratch_N  : N real perturbed cells OF THE TEST LINE -- the m5 N* axis ("what is the FM worth, in
                         real cells of the line you actually care about?"). NOTE this arm DOES see real test-line
                         cells: it is the data-equivalence yardstick, NOT a zero-shot arm, and it must never be
                         quoted as "the student beat the teacher" (the 4n/4q error).
        distilled_plus_N : teacher (training lines) + those N real test-line cells.
      HEADLINE: does the distilled student reach the TEACHER's own zero-shot C32 score -- and does it beat
      `realtrain`? If it does both, we have genuinely COMPRESSED STATE: a small model that transfers to an
      unseen cell line, and the teacher's labels are worth more than the real ones we already had.

  --mode specialist  THE DEPLOYABLE ARTEFACT (and it needs no new teacher predictions).
      STATE never saw C32, so its C32 predictions ARE zero-shot. Train ONE drug-conditioned student on those
      predictions -- ZERO real C32 perturbation cells -- and test on real C32. The result is a small model that
      predicts drug response in a cell line for which NO perturbation experiment was ever run. That is the
      artefact a biologist could use, and `fromscratch_N` says how many real cells it is worth.

EVERY ARM IS THE SAME STUDENT, THE SAME BUDGET, THE SAME CONTROL-CELL POOL. Only the SUPERVISION SOURCE moves --
the M3/M4 fairness fix (4n/4q), carried forward.

NULL TEACHER (mandatory -- 6ce). `--null_teacher derange` re-points each drug at ANOTHER drug's teacher cells.
The manifold, the batch structure, the cell realism and the counts are preserved BIT-FOR-BIT (91.7% of STATE's
output by norm is a shared global cell state; raw per-drug means are cosine 0.993 apart) and ONLY the
drug<->response mapping dies. A gain that SURVIVES the derangement is not drug knowledge.

Usage:
  m6_state_protocol.py --mode specialist --test_line C32 --state_sim <C32_simulated.h5ad>
  m6_state_protocol.py --mode crossline  --test_line C32 --train_sims <line>=<sim.h5ad> ...
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import h5py
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "set_distill"))

import eval_wellcalibrated as E  # noqa: E402
import labkit  # noqa: E402
from energy import energy_distance_torch  # noqa: E402
from model import SetStudent, StateSetStudent, DrugAdapterStudent  # noqa: E402
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL, PLATE_DIR  # noqa: E402
from m2d_paper_metrics import vsrest_t  # noqa: E402
from m5_fair_distillation import self_referenced_deltas, apply_null_teacher  # noqa: E402


def make_student(arch: str, n_drugs: int, dim: int, hidden: int, attn_dropout: float = 0.0):
    """ONE student for ALL drugs, conditioned on a drug one-hot -- as STATE is.

    `attn_dropout` (DEFAULT 0.0, byte-identical) is forwarded to the StateSetStudent backbone; it is >0 ONLY for
    the §genfamily R-Drop arm (a per-forward stochasticity source). The MLP `SetStudent` ignores it.

    This is the structural difference from m5, which fitted a separate student per drug with an INERT
    conditioning vector (always index 0 of a 2-dim one-hot). Here `n_perts = n_drugs`, so the drug embedding is
    real, is LEARNED, and is SHARED ACROSS CELL LINES -- which is the only reason zero-shot transfer to a
    held-out line is possible at all.
    """
    if arch == "mlp":
        return SetStudent(n_perts=n_drugs, dim=dim, hidden=hidden)
    if arch.startswith("state_"):
        rest = arch.split("_", 1)[1]                      # e.g. "xs", "s", or "xs_lora4"
        # §6gv DRUG-CONDITIONAL LOW-RANK ADAPTER: arch `state_<size>_lora<r>` wraps the shared <size> backbone with
        # a per-drug rank-<r> output adapter (DrugAdapterStudent). Plain `state_<size>` is untouched => byte-identical
        # to every prior run. `_lora0` collapses to the plain backbone (the disabled fallback, no adapter params).
        if "_lora" in rest:
            size, _, r = rest.partition("_lora")
            rank = int(r)
            if rank <= 0:
                return StateSetStudent(n_perts=n_drugs, dim=dim, size=size, attn_dropout=attn_dropout)
            return DrugAdapterStudent(n_perts=n_drugs, dim=dim, size=size, rank=rank)
        return StateSetStudent(n_perts=n_drugs, dim=dim, size=rest, attn_dropout=attn_dropout)
    raise SystemExit(f"unknown --student_arch {arch!r}")


def cloud_weights(clouds) -> np.ndarray:
    """P(cloud) at each training step: pick a DRUG uniformly, then a SUPERVISION SOURCE uniformly, then one of
    that source's clouds uniformly. Returns a probability vector aligned with `clouds`.

    WHY NOT UNIFORM OVER THE CLOUD LIST -- this is the M3 confound, back for a second try (4n/4q).
    `crossline` supervises each drug with FOUR teacher clouds (one per training line) but ONE real cloud, so a
    uniform draw over the concatenated list hands the TEACHER **79.5%** of `distilled_plus`'s gradient steps and
    the real cells 20.6% (measured). That arm would then be `distilled` wearing a different name, and the
    "teacher adds value on top of data" read would be an artefact of who got the optimiser budget -- exactly the
    unequal-budget bug that invalidated the first M3. It also lets a drug that is MISSING from one line's sim
    quietly get 3/4 of the gradient steps its neighbours get.

    Balancing on (drug, source) makes every drug and every source get the same share in EVERY mode. When the
    clouds are already balanced (specialist: 1 teacher + 1 real cloud per drug) the weights come out uniform and
    the sampler falls back to the plain uniform draw -- bit-for-bit the old behaviour.
    """
    n_src, n_cl = {}, {}
    for d, _, s in clouds:
        n_src.setdefault(d, set()).add(s)
        n_cl[(d, s)] = n_cl.get((d, s), 0) + 1
    w = np.array([1.0 / (len(n_src) * len(n_src[d]) * n_cl[(d, s)]) for d, _, s in clouds], dtype=np.float64)
    return w / w.sum()


def train_multidrug(clouds, ctrl_pool, dim, n_drugs, steps, bs, device, seed, hidden, arch):
    """Train ONE student across many (drug, cell-line, supervision-source) clouds.

    `clouds`: list of (drug_index, np.ndarray[n_cells, dim], source_tag). Each step samples a cloud from
    `cloud_weights` -- uniform over DRUGS and over SOURCES, never over the raw cloud list -- so no drug is
    dominated by an abundant neighbour and no supervision source is handed more optimiser budget than the other.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G = make_student(arch, n_drugs, dim, hidden).to(device)
    opt = torch.optim.Adam(G.parameters(), lr=1e-3)
    C = torch.tensor(ctrl_pool, device=device)
    T = [(int(d), torch.tensor(x, device=device), s) for d, x, s in clouds if len(x) > 0]
    if not T:
        return G
    w = cloud_weights([(d, None, s) for d, _, s in T])
    uniform = bool(np.allclose(w, w[0]))            # the balanced weights ARE uniform => keep the old RNG path
    for _ in range(steps):
        i = int(rng.integers(0, len(T))) if uniform else int(rng.choice(len(T), p=w))
        d, t, _ = T[i]
        b = min(bs, len(t))
        tgt = t[torch.randint(0, len(t), (b,), device=device)]
        ctrl = C[torch.randint(0, len(C), (b,), device=device)]
        loss = energy_distance_torch(G(ctrl, d), tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    return G


def load_line(getX, cn_codes, dg_codes, line_code, drug_codes, gsel, n_cells, min_cells):
    """REAL cells of one cell line, gene-selected: {drug_code: X[:n_cells, gsel]}.

    Used for `crossline`'s teacher-free bar (`realtrain`): the same student, the same training lines, the same
    drugs -- REAL labels instead of the teacher's predicted ones. Only rows already in the read block are
    touched (the caller pre-reads exactly `drug_codes` x `n_cells` per line).
    """
    m = cn_codes == line_code
    out = {}
    for dc in drug_codes:
        ii = np.where(m & (dg_codes == dc))[0][:n_cells]
        if len(ii) >= min_cells:
            out[dc] = getX(ii)[:, gsel]
    return out


def gene_selection_rows(mode, cn_codes, dg_codes, rows, test_code, train_codes, ctrl_code, n_ctrl):
    """The EXACT row indices gene selection is allowed to see. THE one place a leak could enter, so it is one
    function, and it ends in a data-level guard rather than a comment.

    specialist : the TEST line's CONTROL cells (unperturbed). STATE itself is handed those same control cells at
                 inference -- its C32 predictions are a function of them -- so the student sees no more of the
                 test line than the teacher does, and no perturbation response enters the feature choice.
    crossline  : every cell of the TRAINING lines that was actually READ into the block (perturbed or control).
                 The test line contributes NOTHING at all.

    In BOTH modes the test line's PERTURBED cells are excluded by construction; the `raise` below proves it on
    the actual indices (not by argument) and would fire if anyone re-widened this source.
    """
    if mode == "specialist":
        src = np.where((cn_codes == test_code) & (dg_codes == ctrl_code))[0][:n_ctrl]
    else:
        src = np.asarray(rows)[np.isin(cn_codes[np.asarray(rows)], list(train_codes))]
    bad = src[(cn_codes[src] == test_code) & (dg_codes[src] != ctrl_code)]
    if len(bad):
        raise RuntimeError(f"GENE-SELECTION LEAK: {len(bad)} PERTURBED cells of the test line reached `gsel` "
                           f"(e.g. row {int(bad[0])}). Refusing to report a number from a leaked feature set.")
    return src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["specialist", "crossline"])
    ap.add_argument("--plate", default=os.path.join(PLATE_DIR, "holdout_plate10.h5"))
    ap.add_argument("--test_line", default="C32", help="the HELD-OUT line. STATE never saw it, so its "
                                                       "predictions for it are genuinely zero-shot.")
    ap.add_argument("--train_lines", default="PANC-1,Hs 766T,HOP62,HepG2/C3A",
                    help="crossline mode: the lines the STUDENT may train on. The test line is NEVER among them.")
    ap.add_argument("--state_sim", required=True, help="specialist: STATE's predictions for the TEST line")
    ap.add_argument("--train_sims", default="", help="crossline: 'LINE=path.h5ad,LINE=path.h5ad' -- STATE's "
                                                     "predictions for the TRAINING lines")
    ap.add_argument("--dim", type=int, default=2000)
    ap.add_argument("--Ns", default="397")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--student_arch", default="state_xs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_drugs", type=int, default=30)
    ap.add_argument("--min_cells", type=int, default=400)
    ap.add_argument("--n_cells", type=int, default=800)
    ap.add_argument("--n_ctrl", type=int, default=2000)
    ap.add_argument("--null_teacher", default="none", choices=["none", "derange", "pool"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # ---- validate the INVOCATION before touching a 38 GB plate. Fail in seconds, not 40 minutes in. ---------
    train_lines = [x.strip() for x in args.train_lines.split(",") if x.strip()]
    if args.mode == "crossline":
        if not args.train_sims:
            raise SystemExit("--mode crossline needs --train_sims 'LINE=path.h5ad,...' (STATE's predictions for "
                             "the TRAINING lines). Generate them with `state tx predict` per line.")
        if args.test_line in train_lines:
            raise SystemExit(f"--test_line {args.test_line!r} is ALSO in --train_lines. That is the whole "
                             f"experiment, inverted: the held-out line would be trained on.")
        sim_lines = [s.partition("=")[0].strip() for s in args.train_sims.split(",")]
        if args.test_line in sim_lines:
            raise SystemExit(f"--train_sims contains a sim for the TEST line {args.test_line!r}. The student may "
                             f"not be supervised by ANY prediction for the held-out line in crossline mode.")
        for s in args.train_sims.split(","):
            if "=" not in s:
                raise SystemExit(f"--train_sims entry {s!r} is not 'LINE=path.h5ad'")

    args.plate = labkit.require(args.plate, "plate h5")
    args.state_sim = labkit.require(args.state_sim, "teacher sim for the TEST line")
    labkit.no_clobber(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    prng = np.random.default_rng(args.seed + 20260713)
    Ns = [int(x) for x in args.Ns.split(",")]
    print(f"[device] {device}  [mode] {args.mode}  [arch] {args.student_arch}", flush=True)

    f = h5py.File(args.plate, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    ctrl_code = dg_cats.index(CONTROL)
    if args.test_line not in cn_cats:
        raise SystemExit(f"--test_line {args.test_line!r} is not in the plate ({cn_cats})")
    test_code = cn_cats.index(args.test_line)
    for ln in (train_lines if args.mode == "crossline" else []):
        if ln not in cn_cats:
            raise SystemExit(f"--train_lines contains {ln!r}, which is not in the plate ({cn_cats})")

    # ---- drugs: the SAME set in every line, so the one-hot is shared and transfer is possible ----------
    tm = cn_codes == test_code
    elig = [dc for dc, name in enumerate(dg_cats)
            if name != CONTROL and int((tm & (dg_codes == dc)).sum()) >= args.min_cells]
    drug_codes = sorted(prng.choice(elig, min(args.max_drugs, len(elig)), replace=False).tolist())
    didx = {dc: i for i, dc in enumerate(drug_codes)}     # dense drug index for the one-hot
    n_drugs = len(drug_codes)
    print(f"[drugs] {n_drugs} of {len(elig)} eligible (SEEDED RANDOM sample, seed {args.seed} redraws them)",
          flush=True)

    # ---- gene selection: TRAIN + control cells ONLY. The test line's perturbed cells never touch it. -----
    train_codes = [] if args.mode == "specialist" else [cn_cats.index(x) for x in train_lines]
    need_lines = train_codes + [test_code]
    # Read ONLY the rows we will actually use -- the selected drugs (capped at --n_cells each) plus the control
    # pools. Reading every cell of a line is 150k+ rows over sshfs and dominates the runtime for no benefit.
    want = []
    for lc in need_lines:
        lm = cn_codes == lc
        for dc in drug_codes:
            want.append(np.where(lm & (dg_codes == dc))[0][: args.n_cells])
        want.append(np.where(lm & (dg_codes == ctrl_code))[0][: args.n_ctrl])
    rows = np.unique(np.concatenate(want))
    print(f"[data] reading {len(rows):,} rows ({len(need_lines)} line(s) x {n_drugs} drugs + controls)", flush=True)
    block = _read_rows(f["obsm"]["X_hvg"], rows).astype(np.float32)
    pos = {int(g): k for k, g in enumerate(rows)}
    getX = lambda ii: block[[pos[int(x)] for x in ii]]                       # noqa: E731

    # HVGs from the test line's CONTROLS (specialist) or from the TRAINING lines (crossline) -- NEVER from the
    # test line's perturbed cells. A leak here is the 6cg defect, and it would be worse in crossline mode.
    # `gene_selection_rows` owns that rule and PROVES it on the row indices; it also keeps the source inside the
    # block that was actually read (the old crossline expression asked for every row of every training line --
    # including drugs that were never read -- and died with a KeyError, which is why crossline had never run).
    gsrc = gene_selection_rows(args.mode, cn_codes, dg_codes, rows, test_code, train_codes, ctrl_code, args.n_ctrl)
    gpool = getX(gsrc)
    gsel = np.argsort(-gpool.var(0))[: args.dim]
    if len(gsel) < args.dim:            # --dim > n_genes: every downstream shape (mean_baseline!) must follow
        print(f"[genes] WARNING --dim {args.dim} > {len(gsel)} genes available; using {len(gsel)}", flush=True)
        args.dim = len(gsel)
    print(f"[genes] top-{args.dim} HVGs from {len(gsrc):,} "
          f"{'test-line CONTROL' if args.mode == 'specialist' else 'TRAINING-line'} cells"
          f" only -- the test line's PERTURBED cells never touch gene selection", flush=True)

    # ---- the TEST line: real perturbed cells, split into TR (rationed) / TE (scored) ----------------------
    # TR and TE are a DISJOINT partition of the same permuted row list, and the row indices are written to
    # provenance.npz so the split can be audited from disk rather than taken on trust. TE feeds the METRIC ONLY
    # (`DT`); it never enters gene selection, the DEG weights `W`, or any arm's training set.
    TR, TE, tr_rows, te_rows = {}, {}, {}, {}
    for dc in drug_codes:
        ii = np.where(tm & (dg_codes == dc))[0][: args.n_cells]
        ii = ii[prng.permutation(len(ii))]                                   # kill the file-order/well confound
        h = len(ii) // 2
        tr_rows[dc], te_rows[dc] = ii[:h], ii[h:2 * h]
        TR[dc] = getX(tr_rows[dc])[:, gsel]
        TE[dc] = getX(te_rows[dc])[:, gsel]
    # The control pool is split the SAME way (seeded permutation, not file order): row order in a plate H5 tracks
    # the well/barcode layout, so an unpermuted split would put the TRAIN controls and the EVAL controls in
    # different wells -- the 6cg defect (3), which m6 removes for the perturbed cells and must not reintroduce
    # for the controls. Controls are unperturbed and are available to EVERY arm and to the teacher alike.
    ctrl_te_ii = np.where(tm & (dg_codes == ctrl_code))[0][: args.n_ctrl]
    ctrl_te_ii = ctrl_te_ii[prng.permutation(len(ctrl_te_ii))]
    Xc = getX(ctrl_te_ii)[:, gsel]
    hc = len(Xc) // 2
    ctrl_tr, ctrl_te = Xc[:hc], Xc[hc:]

    # ---- metric objects (real data only) -----------------------------------------------------------------
    W = {dc: E.deg_weights(np.nan_to_num(
        vsrest_t(TR[dc], np.vstack([TR[o] for o in drug_codes if o != dc])), nan=0.0)) for dc in drug_codes}
    DT = self_referenced_deltas({dc: TE[dc].mean(0) for dc in drug_codes})

    # ---- the TEACHER's cells -----------------------------------------------------------------------------
    import anndata as ad
    def sim_for(path, keep):
        S = ad.read_h5ad(labkit.require(path, "teacher sim"))
        sx = np.asarray(S.obsm["X_hvg"], dtype=np.float32)[:, gsel]
        sp = S.obs["drugname_drugconc"].astype(str).values
        return {dc: sx[sp == dg_cats[dc]] for dc in keep if (sp == dg_cats[dc]).sum() >= 20}

    SIM_TEST = sim_for(args.state_sim, drug_codes)          # STATE's ZERO-SHOT predictions for the test line

    # `SUP_LINES` = one {drug: teacher cells} dict PER SUPERVISING LINE. The per-line structure is kept (rather
    # than vstacked) so that (a) the sampler can balance the sources drug-by-drug and (b) the NULL teacher can be
    # applied line-by-line, which preserves the cloud structure of the real run EXACTLY -- a null with a
    # different number of clouds per drug is not a matched control.
    if args.mode == "specialist":
        SUP_LINES = [(args.test_line, SIM_TEST)]
        print(f"[specialist] teacher supervision = STATE's ZERO-SHOT predictions for {args.test_line} "
              f"({len(SIM_TEST)} drugs). The student sees NO real perturbed cells of {args.test_line}.",
              flush=True)
    else:
        SUP_LINES = [(spec.partition("=")[0].strip(), sim_for(spec.partition("=")[2].strip(), drug_codes))
                     for spec in args.train_sims.split(",")]
        print(f"[crossline] teacher supervision = STATE's predictions for the TRAINING lines "
              f"({', '.join(l for l, _ in SUP_LINES)}); the student is then scored ZERO-SHOT on "
              f"{args.test_line}, which it has NEVER seen.", flush=True)

    # ---- NULL-TEACHER CONTROL (mandatory) ----------------------------------------------------------------
    # Applied PER LINE, so the derangement/pooling is identical in every line (same seed, same drug list => same
    # permutation) and the number of teacher clouds per drug is unchanged. Keys here are integer drug CODES.
    if args.null_teacher != "none":
        SUP_LINES = [(ln, apply_null_teacher(S, sorted(S), args.null_teacher, args.seed)) for ln, S in SUP_LINES]

    SUP = {dc: [] for dc in drug_codes}
    for _, S in SUP_LINES:
        for dc, x in S.items():
            SUP[dc].append(x)

    # ---- the arms ----------------------------------------------------------------------------------------
    n_eval = {dc: len(TE[dc]) for dc in drug_codes}
    cte = torch.tensor(ctrl_te[rng.integers(0, len(ctrl_te), size=max(n_eval.values()))], device=device)

    def fit(clouds):
        """One student, `args.steps` gradient steps, on `clouds` = [(drug_idx, cells, source_tag)]."""
        G = train_multidrug(clouds, ctrl_tr, args.dim, n_drugs, args.steps, args.bs,
                            device, args.seed, args.hidden, args.student_arch)
        out = {}
        with torch.no_grad():
            for dc in drug_codes:
                out[dc] = G(cte[: n_eval[dc]], didx[dc]).cpu().numpy().astype(np.float64).mean(0)
        return out

    preds = {"STATE_zeroshot": {dc: SIM_TEST[dc].mean(0) for dc in drug_codes if dc in SIM_TEST},
             "mean_baseline": {dc: np.zeros(args.dim) for dc in drug_codes}}
    if args.null_teacher != "none" and args.mode == "specialist":
        # LEAKAGE CHECK (m5's): how good is the WRONG drug's teacher? If this lands near STATE_zeroshot the null
        # is WEAK and nothing can be concluded from the run. Only defined in specialist (in crossline the null
        # teacher predicts the TRAINING lines, so it has no C32 prediction of its own).
        preds["STATE_zeroshot_null"] = {dc: S[dc].mean(0) for _, S in SUP_LINES for dc in S}

    tea_clouds = [(didx[dc], x, "teacher") for dc, v in SUP.items() for x in v]
    preds["distilled"] = fit(tea_clouds)                                     # teacher only, 0 real TEST cells

    if args.mode == "crossline":
        # THE TEACHER-FREE BAR: the same student on the REAL cells of the same TRAINING lines. Same lines, same
        # drugs, same number of clouds per drug -- only the LABELS change (real, not predicted). Also ZERO real
        # perturbed cells of the test line, so it is scored zero-shot exactly like `distilled`.
        real_train = [(didx[dc], x, "real")
                      for lc in train_codes
                      for dc, x in load_line(getX, cn_codes, dg_codes, lc, drug_codes, gsel,
                                             args.n_cells, args.min_cells).items()]
        preds["realtrain"] = fit(real_train)

    for N in Ns:
        real = []
        for dc in drug_codes:
            tr = TR[dc]
            real.append((didx[dc], tr if len(tr) <= N else tr[rng.choice(len(tr), N, replace=False)], "real"))
        preds[f"fromscratch_{N}"] = fit(real)
        preds[f"distilled_plus_{N}"] = fit(tea_clouds + real)

    # ---- score -------------------------------------------------------------------------------------------
    def med(name):
        P = preds[name]
        D = self_referenced_deltas({dc: P[dc] for dc in P})
        return float(np.median([E.r2_w(DT[dc], D[dc], W[dc]) for dc in D]))

    res = {k: med(k) for k in preds}
    print(f"\n==== M6 [{args.mode}] test_line={args.test_line}  {n_drugs} drugs  arch={args.student_arch} ====")
    for k, v in res.items():
        print(f"  {k:<24} R2_w = {v:+.4f}")
    print("\n  READ: does `distilled` reach STATE_zeroshot? If yes, the FM has been COMPRESSED into a small,")
    print("        drug-conditioned model that transfers to a cell line with NO perturbation data.")
    if args.mode == "crossline":
        print("        And is it ABOVE `realtrain` (the same student on the same lines' REAL cells)? If not, the")
        print("        teacher's labels bought nothing that the labels we already had do not.")
    print("        N* (where fromscratch_N overtakes it) is what that model is WORTH, in real cells -- but note")
    print("        `fromscratch_N` SEES real cells of the test line, so it is a yardstick, NOT a zero-shot arm.")

    os.makedirs(args.out, exist_ok=True)
    json.dump({"mode": args.mode, "test_line": args.test_line, "train_lines": args.train_lines,
               "n_drugs": n_drugs, "dim": args.dim, "Ns": Ns, "steps": args.steps, "seed": args.seed,
               "student_arch": args.student_arch, "null_teacher": args.null_teacher,
               "median_r2_w": res}, open(os.path.join(args.out, "summary.json"), "w"), indent=2)

    # PROVENANCE, so the leak claim is AUDITABLE FROM DISK and not from a docstring: the exact rows that gene
    # selection saw, the exact TR/TE partition of the test line, the DEG weights, and every arm's per-drug
    # predicted mean (which also lets the run be re-scored without retraining).
    prov = {"gsel": gsel, "gsel_rows": np.asarray(gsrc), "drug_codes": np.asarray(drug_codes),
            "test_code": np.asarray([test_code]), "train_codes": np.asarray(train_codes, dtype=int),
            "ctrl_rows": ctrl_te_ii, "W": np.stack([W[dc] for dc in drug_codes])}
    for dc in drug_codes:
        prov[f"tr_rows_{dc}"] = tr_rows[dc]
        prov[f"te_rows_{dc}"] = te_rows[dc]
    for k, P in preds.items():
        prov[f"pred_{k}"] = np.stack([P[dc] for dc in sorted(P)])
        prov[f"preddrugs_{k}"] = np.asarray(sorted(P))
    np.savez_compressed(os.path.join(args.out, "provenance.npz"), **prov)
    print(f"\n[done] wrote {args.out}/summary.json + provenance.npz")


if __name__ == "__main__":
    main()
