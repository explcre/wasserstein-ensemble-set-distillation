"""M5: the FAIR distillation experiment. What is the foundation model's pretraining worth, in real cells?

WHY M3/M4 WERE NOT FAIR (recorded in EXPERIMENTS.md §4n/§4q). Those compared a student trained on the held-out
line's REAL perturbed cells against STATE, which is *structurally forbidden* from seeing that line (zero-shot).
"Student beats teacher" there only says: target-domain labels beat no labels. It is not a model claim.

THE FIX. Move the asymmetry out of the MODEL and into the SUPERVISION SOURCE. Compare identical small students
-- same architecture, same gradient steps, same control-cell pool -- differing ONLY in what supervises them:

  * distilled          : trained on STATE's PREDICTED cells for this line.  0 real perturbed cells.
  * fromscratch_N      : trained on N real perturbed cells.                 N real cells.
  * distilled_plus_N   : trained on both (alternating batches).             N real cells.
  * STATE_zeroshot     : the teacher's own predictions (reference; 0 real). N-independent.
  * mean_baseline      : predict zero delta (reference).                    N-independent.

Then N* = the N at which `fromscratch_N` catches `distilled`. This is the **data-equivalent value of the FM**:
"the teacher's pretraining is worth about N* real cells of the target cell line." Below N*, distillation
transfers signal the data cannot supply; above N*, collect cells instead. Nothing is unfair, because both arms
are the same student and neither is handed an advantage the other is denied by construction.

REFERENCING (closes a leak). Every predictor is referenced to ITS OWN mu_all (the mean of its own per-drug
predicted means), exactly as `drug_distill_flagship.py` does (mu_p for predictions, mu_r for truth). Referencing
STATE's cells to the REAL mu_all would (a) charge the teacher a constant frame offset -- which once made STATE
read R2_w = -20.8 -- and (b) leak real perturbed data into an arm defined to use none.

BUDGET. All students get identical gradient steps (see the [budget] line). Control cells (unperturbed) are
available to every arm, as they are in any real deployment; only REAL PERTURBED cells are rationed.

Usage: <tx1-python> m5_fair_distillation.py --line C32 --dim 2000 --Ns 0,8,32,128,397 --state_sim <sim.h5ad>
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np
import h5py
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "set_distill"))
import metrics as M  # noqa: E402
import labkit as _lk  # noqa: E402
import eval_wellcalibrated as E  # noqa: E402
from energy import energy_distance_torch  # noqa: E402
from model import SetStudent, StateSetStudent  # noqa: E402
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL, PLATE_DIR  # noqa: E402
from m2d_paper_metrics import vsrest_t  # noqa: E402


# =============================================================================================================
# SSD PATH RESOLUTION -- kill this bug CLASS, not another instance of it.
#
# The data root is mounted at DIFFERENT absolute paths depending on the node: natively at $SCD_DATA on
# the node that owns the disk, and via sshfs at one of $SCD_DATA_ALT elsewhere. Any
# path baked into a module constant (PLATE_DIR), a config file, or a default argument is therefore WRONG on some
# node -- and it fails 40 minutes in, at the first read, not at submit time.
#
# This has now bitten the project FIVE times (the drug-ablation config, the temperature sweep's h5ad, the
# temperature sweep's config, this plate file...). Each time it was patched at the call site, so the next caller
# hit it again. Patching instances does not fix a class. `resolve_ssd` + a hard existence check at startup does:
# every path entering this script is rewritten for the node it is actually on, and a bad one dies in SECONDS
# with a message naming the file.
# =============================================================================================================
SSD_ROOTS = tuple(
    r for r in (os.environ.get("SCD_DATA", "data"),
                *(x for x in os.environ.get("SCD_DATA_ALT", "").split(":") if x)) if r
)


def resolve_ssd(path: str) -> str:
    """Rewrite an SSD path for whichever mount root exists on THIS node. Returns `path` unchanged if it is
    already readable or is not an SSD path at all."""
    if not path or os.path.exists(path):
        return path
    for src in SSD_ROOTS:
        if path.startswith(src):
            tail = path[len(src):]
            for dst in SSD_ROOTS:
                cand = dst + tail
                if os.path.exists(cand):
                    return cand
    return path


def require(path: str, what: str) -> str:
    """Resolve `path` for this node and DIE LOUDLY if it still is not readable. Fail in seconds, not mid-run."""
    p = resolve_ssd(path)
    if not os.path.exists(p):
        raise SystemExit(
            f"FATAL: {what} not readable from {os.uname().nodename}: {path!r}\n"
            f"       (tried SSD roots {SSD_ROOTS}). This is the path-translation bug -- the SSD is mounted at a "
            f"different absolute path on each node. Pass an existing path, or stage the file."
        )
    return p


def make_student(arch: str, d: int, hidden: int):
    """MLP (the published student) or the TEACHER'S OWN architecture, scaled down (6bc).

    The MLP maps each control cell INDEPENDENTLY, so it can only learn a mean shift -- it cannot express the
    teacher's bidirectional attention ACROSS the 256-cell set at any width. `state_*` keeps that inductive bias.
    """
    if arch == "mlp":
        return SetStudent(n_perts=1, dim=d, hidden=hidden)
    if arch.startswith("state_"):
        return StateSetStudent(n_perts=1, dim=d, size=arch.split("_", 1)[1])
    raise SystemExit(f"unknown --student_arch {arch!r} (mlp | state_xs | state_s | state_m | state_l)")


# A held-out slice must be a MEASUREMENT, not noise. Below MIN_VAL cells on EITHER side of the split there is
# nothing to early-stop on, and a cloud that small (the `fromscratch_8` arm) can never be validated at all --
# which is why the feasibility of validation has to be decided for the WHOLE RUN, not per call (see
# `val_feasibility` and --val_policy).
MIN_VAL = 16


def can_validate(n: int, val_frac: float, min_val: int = MIN_VAL) -> bool:
    """Can a cloud of `n` cells support an honest train/val split at `val_frac`? Both sides need >= min_val."""
    if val_frac <= 0:
        return False
    n_val = int(round(n * val_frac))
    return n_val >= min_val and n - n_val >= min_val


def val_feasibility(arm_clouds: dict, val_frac: float):
    """(every_arm_validatable, [arms that are NOT]) for `{arm_name: [cloud sizes it trains on]}`.

    THE POINT. Best-val checkpoint selection protects an arm from overfitting. An arm that cannot be validated
    gets no protection and runs the full `--steps` ceiling -- which is precisely the regime that took the MLP to
    R2_w = -20.03. If some arms are protected and others are not, the arms are no longer comparable and N* is an
    artefact of who got early stopping, not of what supervises whom. Since `fromscratch_8` can NEVER be
    validated (you cannot hold out 16 of 8 cells), that decision cannot be made per-arm; it must be made once,
    for the run. main() calls this BEFORE any training and applies --val_policy.
    """
    if val_frac <= 0:
        return True, []                       # validation is off for everyone: uniform, hence fair
    bad = [a for a, sizes in arm_clouds.items() if not all(can_validate(n, val_frac) for n in sizes)]
    return (not bad), bad


def kd_loss(pred_cells, tgt_cells, ctrl_cells, space="raw", eps=1e-3):
    """KD loss between the student's predicted cells and the teacher's.

    ===========================================================================================================
    ⛔⛔ 6dz -- **`raw` IS THE ANSWER. BOTH OF MY "FIXES" WERE WRONG.** Do not "improve" this again without
    reading 6dy/6dz first; two plausible, principled-sounding reweightings both made it strictly worse.

    THE QUESTION: is the KD loss (energy distance, = STATE's own objective) aligned with the METRIC (Arc's
    cell-eval, whose DE metrics are rank/significance based)? **YES. It is well aligned.** Measured over 15
    perturbed students scored with Arc's OWN MetricsEvaluator, Spearman(-loss, metric):

        metric                     raw       zscore
        pearson_delta            +0.939     -0.318
        de_direction_match       +0.914     -0.411
        discrimination_score_l2  +0.989     -0.248

    `raw` tracks every cell-eval metric almost perfectly. There was nothing to fix.

    WHY MY DIAGNOSIS WAS A NON-SEQUITUR. I argued: energy distance is scale-weighted (top-200 genes carry 89% of
    the delta) while DE metrics are rank-weighted, therefore the loss ignores genes the metric counts. **But
    cell-eval's DE metrics are THEMSELVES dominated by the loud genes** -- a dropout gene *cannot be significantly
    DE*. The `loud_only` student scores the HIGHEST de_overlap of all 15. The two "different geometries" agree.

    THE DEAD ENDS, kept so nobody re-invents them:
      * `delta` -- a NO-OP. Energy distance is translation-invariant (verified on real clouds: 1.4e-8 in fp64), so
        subtracting the control mean from both sides changes nothing.
      * `zscore` -- **ACTIVELY HARMFUL, and it is retained ONLY as a documented failure.** 559 of 2000 genes
        (27.9%) have control SD **exactly 0**, so `clamp_min(1e-3)` does not GUARD dropout genes, it AMPLIFIES
        them 1000x: it hands **99.35% of the objective to genes that are zero in every control cell**. Energy
        distance is **median-seeking** on such genes, so their optimum is 0 -- and zscore's global optimum becomes
        **the student that predicts NOTHING** (loss RISES 4.35x as the student gets more correct). It also breaks
        arm-comparability: `ctrl_cells` is the per-step BATCH, so `fromscratch_8` (b=8, 1594 genes clamped) and
        `distilled` (b=256, 889 clamped) optimise DIFFERENT objectives. Head-to-head at equal budget it LOSES on
        every DE metric (de_spearman_sig -0.495, pearson_delta -0.033, discrimination -0.063).
        And once the clamp is made SAFE (a percentile of the non-zero SDs), the max/median weight ratio collapses
        to 1.0 -- **it stops doing anything at all.**

    Pinned by `experiments/tests/test_kd_space.py`, whose `test_zscore_VIOLATES_the_contract_and_prefers_the_null_
    student` will FAIL LOUDLY if anyone "fixes" zscore without re-running the cell-eval comparison.
    ===========================================================================================================
    """
    if space == "raw":
        return energy_distance_torch(pred_cells, tgt_cells)
    if space == "delta":                                                   # provably == raw; see docstring
        mu = ctrl_cells.mean(dim=0, keepdim=True)
        return energy_distance_torch(pred_cells - mu, tgt_cells - mu)
    if space == "zscore":                                                  # BROKEN. Documented failure only.
        sd = ctrl_cells.std(dim=0, keepdim=True).clamp_min(eps)
        return energy_distance_torch(pred_cells / sd, tgt_cells / sd)
    raise SystemExit(f"unknown --kd_space {space!r} (raw | delta | zscore)")


def train_student(targets, ctrl_pool, d, steps, bs, device, seed, hidden, weights=None, arch="mlp",
                  kd_space="raw",
                  val_frac=0.0, eval_every=250, lr=1e-3):
    """Per-drug generator trained to match one or more target clouds (alternating batches).

    `targets`: list of (n_i, d) arrays. Sampling a target uniformly at each step means an arm supervised by
    two sources sees each ~steps/2 times; total gradient steps are identical across arms, so no arm is
    optimisation-starved (the confound that invalidated the first M3).

    TRAIN-TO-CONVERGENCE (`val_frac > 0`).  A FIXED step budget is not a fair comparison across architectures:
    every arch was being read at a budget tuned for the smallest one. Measured (6cd): at 1500 steps the larger
    `state_s` scores BELOW `state_xs` -- which says nothing about capacity, only that it was never trained to
    convergence -- while at 24000 steps the MLP OVERFITS so hard that `distilled` collapses to **-20.03**. Both
    ends of the bracket are wrong, so neither is "full training".

    The fix is not more steps. It is to hold out a VALIDATION slice of each target cloud, evaluate the same
    energy loss on it every `eval_every` steps, and RETURN THE BEST-VALIDATION CHECKPOINT rather than the final
    one. Then a generous `steps` can no longer overfit (the best iterate is kept) and a large arch can no longer
    be under-trained (it simply peaks later). Every arch is read at ITS OWN optimum, and the budget ceases to be
    a confound instead of being swept.

    The split is taken INSIDE each target cloud, so it is identical in kind for every arm (the teacher arm
    validates on held-out TEACHER cells; the real arm on held-out REAL cells) and it NEVER touches TE[d], the
    test half. `val_frac=0` reproduces the old fixed-budget behaviour bit-for-bit.

    CAVEAT THE CALLER MUST HONOUR. A cloud smaller than 2*MIN_VAL cannot be split, and this function then falls
    back to the fixed budget for the WHOLE call. Silently, that would make `distilled` (300 teacher cells,
    early-stopped) incomparable with `fromscratch_8` (8 real cells, no early stopping, free to overfit for the
    entire ceiling) -- a confound that inflates N* in the teacher's favour. So the caller must decide whether
    validation is feasible for EVERY arm before training anything: see `val_feasibility` / --val_policy.
    """
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    G = make_student(arch, d, hidden).to(device)
    opt = torch.optim.Adam(G.parameters(), lr=lr)
    T_all = [torch.tensor(t, device=device) for t in targets if len(t) > 0]
    C = torch.tensor(ctrl_pool, device=device)
    if not T_all:
        return G

    # ---- validation split (per target cloud) -------------------------------------------------------------
    T, V = [], []
    if val_frac > 0:
        for t in T_all:
            if not can_validate(len(t), val_frac):
                T, V = T_all, []          # at least one cloud is too small -> no early stopping at all
                break
            n_val = int(round(len(t) * val_frac))
            perm = torch.randperm(len(t), generator=torch.Generator(device="cpu").manual_seed(seed))
            perm = perm.to(t.device)
            V.append(t[perm[:n_val]]); T.append(t[perm[n_val:]])
    else:
        T = T_all
    use_val = bool(V)

    # ---- validation machinery (nothing below touches the RNG unless use_val) -------------------------------
    # A FIXED control batch: the val loss must move because the MODEL moved, not because we redrew the controls.
    on_cuda = str(device).startswith("cuda")
    if use_val:
        vgen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        vctrl = C[torch.randint(0, len(C), (min(bs, len(C)),), generator=vgen).to(C.device)]

    def val_energies():
        """The raw per-cloud val energies, measured with a FIXED noise draw and no side effect on training.

        `SetStudent.forward` draws a fresh N(0,I) noise vector on every call and `.eval()` does NOT disable it
        (it is a generative input, not a regulariser; `StateSetStudent` has neither noise nor dropout, so this
        is the MLP arm's problem -- i.e. the published student, i.e. the arm that collapsed to -20.03). Left
        alone that breaks the selector twice over:

          * the val loss is RE-NOISED at every eval, so argmin over ~100 evals returns the checkpoint with the
            luckiest noise vector rather than the best model -- and `_best_step`, the very number we want to
            read off ("was state_s ever trained to convergence?"), becomes a lottery;
          * each eval CONSUMES global RNG draws, so --eval_every -- a measurement knob -- silently changes the
            training trajectory and hence the returned model.

        Saving the RNG, reseeding it to a fixed value, and restoring it afterwards kills both: the same noise
        vector is used at every eval, and training draws exactly what it would have drawn with no eval at all.
        """
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(device) if on_cuda else None
        torch.manual_seed(seed + 4242)
        G.eval()
        with torch.no_grad():
            L = [float(kd_loss(G(vctrl, 0), v[:min(len(v), bs)], vctrl, space=kd_space)) for v in V]
        G.train()
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        return L

    # Each cloud is scored RELATIVE to its own step-0 (untrained) energy, and the arm's val loss is the mean of
    # those ratios. `distilled_plus` is supervised by two clouds whose energy SCALES differ (the teacher's cells
    # are a tighter, smoother cloud than real cells); on raw energies the larger-scale cloud dictates the
    # checkpoint on its own and the other source effectively does not vote. Dividing each cloud by a positive
    # constant cannot change the argmin for a one-cloud arm, so this is a no-op for `distilled` and for
    # `fromscratch_N` and changes only the arm where two sources must be weighed against each other.
    snap = lambda: {k: v.detach().clone() for k, v in G.state_dict().items()}   # a real deep copy, not a view
    best, trace, scale0 = {"loss": float("inf"), "step": 0, "state": None}, [], None
    if use_val:
        scale0 = val_energies()
        if not all(np.isfinite(s) for s in scale0):
            raise RuntimeError(f"validation energy is not finite at step 0 ({scale0}) -- refusing to select a "
                               f"checkpoint on a broken criterion")
        scale0 = [s if abs(s) > 1e-8 else 1.0 for s in scale0]
        # Step 0 is a CANDIDATE, not just a normaliser. The untrained student is ~predict-control (delta = 0,
        # i.e. `mean_baseline`); if no iterate beats it on held-out cells then that IS the honest answer for
        # this arm -- notably for a NULL teacher, whose student must not be FORCED to move. `_best_val` is then
        # on a calibrated scale: 1.0 = "training never helped", <1 = "it helped, by this factor".
        trace = [1.0]                          # == val_score() at step 0, by construction
        best = {"loss": 1.0, "step": 0, "state": snap()}

    def val_score():
        return float(np.mean([l / s for l, s in zip(val_energies(), scale0)]))

    for step in range(1, steps + 1):
        t = T[int(rng.integers(0, len(T)))]
        b = min(bs, len(t))
        tgt = t[torch.randint(0, len(t), (b,), device=device)]
        ctrl = C[torch.randint(0, len(C), (b,), device=device)]
        loss = kd_loss(G(ctrl, 0), tgt, ctrl, space=kd_space)
        opt.zero_grad(); loss.backward(); opt.step()

        if use_val and (step % eval_every == 0 or step == steps):
            vl = val_score()
            trace.append(vl)
            if vl < best["loss"]:
                best.update(loss=vl, step=step, state=snap())

    if use_val:
        G.load_state_dict(best["state"])
        G._best_step = best["step"]          # surfaced so the caller can report WHERE each arch actually peaked
        G._best_val = best["loss"]
        G._val_trace = trace                 # the exact criterion that was minimised (audited by the tests)
    return G


def self_referenced_deltas(per_drug_means: dict) -> dict:
    """delta_d = mean_d - mu_all(own frame). Each predictor is judged in its OWN frame (flagship convention)."""
    mu = E.mu_all(list(per_drug_means.values()))
    return {d: m - mu for d, m in per_drug_means.items()}


def apply_null_teacher(SIM: dict, drugs: list, mode: str, seed: int) -> dict:
    """NULL TEACHER (the control that decides whether 6cd is a claim or an artefact). Returns a NEW dict.

    6cd measured: with a STATE-architecture student, the teacher lifts the student +0.34 over the teacher-free
    bar. That is EXACTLY the shape of a gain our own null-teacher control has already demolished once, in C2S
    (6al: real 0.611 vs NULL 0.559, t=1.09). So it is not a claim until a null teacher has been run through the
    identical pipeline. The right null is not noise and not a random net: it is a teacher IDENTICAL in every
    respect except the one thing we credit it with.

      * `derange`: each drug gets ANOTHER drug's STATE-predicted cells (a derangement -- no drug may keep its
        own, or the "null" would be partly the real teacher). The cells stay real STATE outputs: same manifold,
        same batch structure, same per-cell realism, same count, and the same SHARED global cell state (measured:
        raw per-drug teacher means are cosine 0.993 apart -- only ~8% of the teacher's output norm is
        drug-specific). ONLY the drug<->response correspondence is destroyed (measured: teacher deltas are
        cosine ~ -0.02 across drugs; the teacher scores R2_w +0.342 on its own drug and -0.098 on a wrong one).
        It therefore preserves the manifold/regularisation prior EXACTLY while removing drug knowledge --
        the alternative hypothesis is fully visible to it.
      * `pool`: cells sampled from all OTHER drugs pooled, so the null teacher's delta is ~0 -- no direction at
        all. This is NOT a weaker null, it is the COMPLEMENTARY one: `derange` substitutes a WRONG direction
        (and so conflates "removing right signal" with "adding wrong signal"), whereas `pool` removes direction
        without adding one, isolating the pure manifold/regularisation effect. Run BOTH; they bracket the claim.

      * gain survives  => NOT drug knowledge; a manifold/regularisation prior. 6cd retracts, as 6al did.
      * gain collapses => the gain IS drug-specific knowledge, and 6cd stands.

    Pairing: this uses its OWN rng (`seed + 9973`), so the caller's `rng` stream is untouched and a null run at
    seed s draws the SAME real-cell subsets and the SAME student init as the real run at seed s -- the two runs
    are paired drug-by-drug, which is what the t-test in 6al wanted. Different `--seed` => different derangement.
    """
    if mode == "none":
        return SIM
    if len(drugs) < 3:
        raise SystemExit(f"--null_teacher {mode!r} needs >=3 drugs (got {len(drugs)}): a derangement of 1 drug "
                         f"does not exist and of 2 is the unique swap; a pool of 1 is a NO-OP. Raise --max_drugs.")
    nrng = np.random.default_rng(seed + 9973)

    if mode == "derange":
        order = list(drugs)
        for _ in range(1000):
            perm = list(nrng.permutation(order))
            if all(a != b for a, b in zip(order, perm)):
                break
        else:
            raise RuntimeError("could not build a derangement of the drug list")  # P(fail) = (1-1/e)^1000
        # Each drug takes ANOTHER drug's cells -- but it must take the SAME NUMBER of them.
        #
        # WHY (an m6 audit finding). A null teacher exists to isolate ONE variable: drug identity. If drug A (23
        # cells) receives drug B's cloud (77 cells), the null arm also supplies 3.3x MORE supervision than the
        # real arm -- so CELL COUNT becomes a second, uncontrolled difference, in the very control meant to have
        # only one. Any gap would then confound "wrong drug" with "more data".
        #
        # In the C32 sim every drug happens to have EXACTLY 300 teacher cells (measured: min=median=max=300,
        # sd=0), so this is a **bit-exact no-op there** and every published null-teacher number is unaffected.
        # But the code never GUARANTEED it, and m6's crossline mode has genuinely uneven clouds (4 cell lines).
        # So the invariant is now enforced rather than assumed: resample the donor cloud to the RECIPIENT's size
        # (subsample if the donor is larger; sample with replacement only if it is smaller).
        out = {}
        for d, p in zip(order, perm):                    # reads the OLD SIM throughout; never mutates it
            donor, n = SIM[p], len(SIM[d])
            if len(donor) == n:
                out[d] = donor                           # the equal-size case: byte-identical to the old behaviour
            else:
                idx = nrng.choice(len(donor), n, replace=len(donor) < n)
                out[d] = donor[idx]
        # INVARIANTS -- checked on the PROPERTY, not on object identity.
        #
        # The old check was `sorted(id(v) for v in out.values()) == sorted(id(v) for v in SIM.values())`, i.e. "the
        # output arrays are the SAME OBJECTS as the input". That tested the IMPLEMENTATION (a by-reference
        # permutation), not the guarantee we actually need -- and it breaks the moment an uneven cloud has to be
        # resampled to the recipient's size, even though the null is then MORE correct, not less.
        #
        # What must hold, and is now checked:
        #   1. `perm` is a DERANGEMENT of `order`  -- a true permutation with NO fixed point (checked above).
        #   2. every drug's cell COUNT is preserved -- so the null supplies exactly as much supervision as the
        #      real teacher, and a gap can never be explained by "more data" (the m6 audit finding).
        #   3. no drug keeps its own cells.
        if not all(len(out[d]) == len(SIM[d]) for d in order):
            raise RuntimeError("derange changed a drug's cell count -- the null would supply a different AMOUNT "
                               "of supervision than the real teacher, confounding the control.")
        kept = [d for d in order if np.array_equal(out[d], SIM[d])]
        if kept:
            raise RuntimeError(
                f"ABLATION IS A NO-OP: derange left {len(kept)} drug(s) holding cells byte-identical to their "
                f"own ({kept[:3]}). Either the permutation has a fixed point, or the teacher's clouds are "
                f"indistinguishable -- in both cases the 'null' teacher is still the REAL one, and any verdict "
                f"read from this run would be fabricated.")
        print(f"[NULL TEACHER: derange] {len(order)} drugs re-pointed; 0/{len(order)} keep their own cells. "
              # keys may be drug NAMES (m5) or integer drug CODES (m6) -- do not assume they are sliceable
              f"e.g. {str(order[0])[:22]!r} <- {str(perm[0])[:22]!r}", flush=True)

    elif mode == "pool":
        allc = np.vstack([SIM[d] for d in drugs])
        owner = np.concatenate([np.full(len(SIM[d]), i) for i, d in enumerate(drugs)])
        out = {}
        for i, d in enumerate(drugs):
            cand = np.where(owner != i)[0]   # EXCLUDE own cells: a pool containing them is ~1/n_drugs REAL teacher
            n = len(SIM[d])
            out[d] = allc[nrng.choice(cand, n, replace=len(cand) < n)]   # per-drug cell count preserved exactly
        print(f"[NULL TEACHER: pool] every drug gets cells sampled from the {len(allc)} pooled teacher cells of "
              f"the OTHER {len(drugs)-1} drugs -- drug identity fully destroyed, 0% self-contamination", flush=True)
    else:
        raise ValueError(f"unknown --null_teacher {mode!r}")

    # PROVE the ablation landed, at the level of the DATA and not of the shuffling code. A tautological check
    # ("the permutation I selected for having no fixed points has no fixed points") proves nothing; a no-op
    # ablation that silently prints "CONTAMINATION" is the single most expensive mistake this project has made
    # (the drug-ablation no-ops, twice). `raise`, not `assert`: python -O must not be able to delete a control.
    same = [d for d in drugs if out[d].shape == SIM[d].shape and np.array_equal(out[d], SIM[d])]
    if same:
        raise RuntimeError(f"NULL TEACHER IS A NO-OP: {len(same)}/{len(drugs)} drugs kept byte-identical teacher "
                           f"cells (e.g. {same[0]!r}). The ablation did not land -- refusing to report a number.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", default=os.path.join(PLATE_DIR, "holdout_plate10.h5"))
    ap.add_argument("--line", default="C32")
    ap.add_argument("--min_cells", type=int, default=400)
    ap.add_argument("--n_cells", type=int, default=800)
    ap.add_argument("--n_ctrl", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=2000)
    ap.add_argument("--Ns", default="8,32,128,397")
    ap.add_argument("--steps", type=int, default=1500,
                    help="MAX gradient steps. With --val_frac>0 this is a CEILING, not a target: the "
                         "best-validation checkpoint is returned, so a generous budget cannot overfit.")
    ap.add_argument("--val_frac", type=float, default=0.0,
                    help="TRAIN-TO-CONVERGENCE (6cf). Hold out this fraction of each target cloud, evaluate the "
                         "energy loss on it every --eval_every steps, and return the BEST-VAL checkpoint instead "
                         "of the final one. 0 = the old fixed-budget behaviour (bit-for-bit). Fixes the budget "
                         "confound: at a fixed 1500 steps state_s is UNDER-trained, at 24000 the mlp OVERFITS to "
                         "R2_w = -20.03. Each arch then peaks at its own step count.")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--val_policy", default="strict", choices=["strict", "run_off", "per_arm"],
                    help="What to do when some arm's cloud is too small to validate (`fromscratch_8` ALWAYS is: "
                         "you cannot hold out 16 of 8 cells). Best-val selection PROTECTS an arm from "
                         "overfitting, so an arm that gets it and an arm that does not are no longer comparable "
                         "-- and the unprotected arms here are exactly the small-N REAL-cell ones, so the bias "
                         "runs in the teacher's favour and INFLATES N*. 'strict' (default): refuse to run and "
                         "name the arms. 'run_off': drop validation for the WHOLE run (uniform = fair, but back "
                         "to a fixed budget). 'per_arm': validate whoever can be validated -- CONFOUNDED, "
                         "recorded as such in summary.json; for diagnostics only, never for a reported N*.")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--student_arch", default="mlp",
                    choices=["mlp", "state_xs", "state_s", "state_m", "state_l"],
                    help="mlp = the PUBLISHED student (3-layer MLP, per-cell, NO cross-cell attention). "
                         "state_* = the TEACHER'S OWN class scaled down (llama + bidirectional attention across "
                         "the 256-cell set). The published -0.29 negative was never tested against a student "
                         "that shares the teacher's inductive bias (6bc).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_drugs", type=int, default=30)
    ap.add_argument("--null_teacher", default="none", choices=["none", "derange", "pool"],
                    help="NULL-TEACHER CONTROL (6cd). 'derange': each drug gets ANOTHER drug's STATE-predicted "
                         "cells -- identical realism/manifold/count, ONLY the drug<->response mapping destroyed "
                         "(substitutes a WRONG direction). 'pool': cells sampled from the OTHER drugs pooled, so "
                         "the null teacher has NO direction at all -- the complementary null, which isolates the "
                         "pure manifold/regularisation effect. Run BOTH: they bracket the claim. 'none': the real "
                         "teacher. A gain that survives either is NOT drug knowledge. Needs >=3 drugs.")
    ap.add_argument("--protocol", default="legacy", choices=["legacy", "strict"],
                    help="legacy = reproduces every existing number BIT-FOR-BIT (kept for comparability), but "
                         "(a) takes the ALPHABETICALLY FIRST max_drugs drugs, (b) selects HVGs using the TEST "
                         "half too (transductive leak), and (c) splits cells by FILE ROW ORDER (well/batch "
                         "confound). strict = seeded RANDOM drug sample (so drug choice enters the error bars), "
                         "HVGs from TRAIN+control cells ONLY, and a seeded random cell split. Paper numbers "
                         "must be strict.")
    # ---------------------------------------------------------------------------------------------------
    # SCORE THE STUDENT WITH **ARC'S OWN CODE** (6dp). Until now the student was scored ONLY with our
    # `median_r2_w` -- a frame-corrected VARIANT that is not even in cell-eval's suite -- while the TEACHER was
    # scored by cell-eval on a DIFFERENT drug set and DIFFERENT cells (including the student's TRAIN half).
    # Teacher and student were therefore never comparable. `--emit_adata` writes the student's predicted cells
    # (and the matching REAL held-out cells) in cell-eval's format, so BOTH can be scored by `cell-eval run` on
    # the SAME drugs and the SAME held-out cells, with THEIR metrics (discrimination_score, pearson_delta,
    # de_overlap, edistance, ...). Our R^2_w becomes an ADDITION, not the only number.
    # ---------------------------------------------------------------------------------------------------
    # -----------------------------------------------------------------------------------------------------
    # BATCH SHORTCUT (6dt). c26.h5ad holds C32 across ALL 14 PLATES, and **86% of C32's drugs live on exactly
    # ONE plate** -- so drug ~= plate. STATE conditions on real CONTROL cells from the matched batch, which lets
    # it score the PLATE OFFSET instead of the DRUG EFFECT. Measured: the same teacher scores 0.57-0.67 on a
    # plate-matched slice and 0.79-0.86 across all 14 plates -- a **+0.14 batch shortcut**.
    # Restricting to ONE plate recovers the identical 150,646 cells we always used, in the CORRECT (log) space,
    # with the confound removed.
    # -----------------------------------------------------------------------------------------------------
    ap.add_argument("--plate_filter", default=None,
                    help="restrict to one plate (e.g. plate10). Kills the drug~plate batch shortcut.")
    ap.add_argument("--emit_adata", default=None,
                    help="directory to write adata_pred.h5ad / adata_real.h5ad for `cell-eval run`")
    ap.add_argument("--emit_arm", default="distilled_plus_397",
                    help="which arm's predicted CELLS to export (the claim is about this arm)")
    ap.add_argument("--kd_space", choices=["raw", "delta", "zscore"], default="raw",
                    help="KD loss space. **USE `raw`.** It is well aligned with cell-eval (Spearman +0.91..+0.99). "
                         "`delta` is a proven NO-OP and `zscore` is ACTIVELY HARMFUL (its optimum is the student "
                         "that predicts nothing); both are retained only as documented failures (6dz).")
    ap.add_argument("--state_sim", required=True)
    ap.add_argument("--out", default=os.environ.get("SCD_REPO", ".") + "/experiments/results_m5")
    args = ap.parse_args()
    # Resolve every input path for THIS node and die in seconds if one is unreadable (see resolve_ssd above).
    args.plate = require(args.plate, "plate h5")
    args.state_sim = require(args.state_sim, "teacher sim h5ad")
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    Ns = [int(x) for x in args.Ns.split(",")]
    print(f"[device] {device}", flush=True)
    print(f"[budget] every student arm: {args.steps} gradient steps (identical)", flush=True)

    f = h5py.File(args.plate, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    lc = cn_cats.index(args.line); line_mask = cn_codes == lc
    if args.plate_filter:
        pl_cats, pl_codes = _cat_codes(f, "plate")
        if args.plate_filter not in pl_cats:
            raise SystemExit(f"--plate_filter {args.plate_filter!r} not in {pl_cats}")
        keep = pl_codes == pl_cats.index(args.plate_filter)
        n_before = int(line_mask.sum())
        line_mask = line_mask & keep
        print(f"[plate] restricted to {args.plate_filter!r}: {int(line_mask.sum()):,} of {n_before:,} "
              f"{args.line} cells. Kills the drug~plate batch shortcut (86% of drugs sit on one plate; "
              f"the teacher scores +0.14 higher across all plates -- 6dt).", flush=True)
    ctrl_code = dg_cats.index(CONTROL)
    drug_idx = {}
    for dci, dname in enumerate(dg_cats):
        if dname == CONTROL:
            continue
        ii = np.where(line_mask & (dg_codes == dci))[0]
        if len(ii) >= args.min_cells:
            drug_idx[dname] = ii[:args.n_cells]
    # =========================================================================================================
    # PROTOCOL. `legacy` reproduces every published number in this project BIT-FOR-BIT and is kept so that old
    # results stay comparable. `strict` fixes three real methodological defects in `legacy`, each of which
    # would, on its own, invalidate an inference drawn from `legacy`:
    #
    #   (1) DRUG SAMPLE. `legacy` takes `all_drugs[:max_drugs]` -- HDF5 category order, i.e. the ALPHABETICALLY
    #       FIRST 30 of 1,138 (5-Fluorouracil, Abiraterone, Acetazolamide, Adagrasib, ...). That is a convenience
    #       sample, not a random one: the median R2_w over it is not an unbiased estimate of the drug population,
    #       and because the set is FIXED, drug-set variability contributes ZERO to our error bars -- so every
    #       reported +- understates the true uncertainty. `strict` draws a SEEDED RANDOM sample, so a different
    #       --seed redraws the drugs and the spread across seeds finally includes which-drugs-you-got.
    #
    #   (2) GENE-SELECTION LEAK. `legacy` computes `gsel` (top-`dim` HVGs by variance) from ALL cells of ALL
    #       drugs -- INCLUDING the test halves -- and only then splits TR/TE. That is transductive feature
    #       selection: the features are chosen with the test data in hand. It is unsupervised (variance only) and
    #       diluted over 1,138 drugs, so the effect is small, but it IS a leak. `strict` computes `gsel` from the
    #       TRAIN halves and the controls ONLY. The test cells never touch feature selection.
    #
    #   (3) NON-RANDOM CELL SPLIT. `legacy` splits each drug's cells by FILE ROW ORDER (`X[:h]` / `X[h:2h]`).
    #       Row order in a plate H5 tracks well/barcode layout, so TR and TE may sit in different wells and the
    #       split is silently confounded with batch. `strict` permutes each drug's cells with a seeded RNG first.
    #
    # Nothing here touches the arms or the metric -- only which drugs, which genes, and which cells. So `strict`
    # is a re-measurement of the SAME experiment under a defensible protocol, and any number that moves between
    # `legacy` and `strict` was an artefact of the protocol, not a finding.
    # =========================================================================================================
    all_drugs = list(drug_idx)
    prng = np.random.default_rng(args.seed + 20260713)      # protocol RNG; kept OFF the main `rng` stream
    if args.protocol == "strict" and 0 < args.max_drugs < len(all_drugs):
        drugs = sorted(prng.choice(all_drugs, args.max_drugs, replace=False).tolist())
        print(f"[protocol=strict] drugs = SEEDED RANDOM sample of {len(drugs)}/{len(all_drugs)} "
              f"(seed {args.seed}); a different --seed redraws them, so drug-set variability enters the error bars",
              flush=True)
    else:
        drugs = all_drugs[: args.max_drugs] if args.max_drugs > 0 else all_drugs
        if args.protocol == "legacy" and 0 < args.max_drugs < len(all_drugs):
            print(f"[protocol=legacy] drugs = the ALPHABETICALLY FIRST {len(drugs)}/{len(all_drugs)} "
                  f"(convenience sample -- fixed across seeds, so it adds NO variance to the error bars)",
                  flush=True)

    ctrl_ii = np.where(line_mask & (dg_codes == ctrl_code))[0]
    ctrl_ii = ctrl_ii if len(ctrl_ii) <= args.n_ctrl else np.sort(rng.choice(ctrl_ii, args.n_ctrl, replace=False))

    Xh = f["obsm"]["X_hvg"]
    need = np.unique(np.concatenate([ctrl_ii] + [drug_idx[d] for d in all_drugs]))
    block = _read_rows(Xh, need).astype(np.float32)
    pos = {int(g): k for k, g in enumerate(need)}
    getX = lambda ii: block[[pos[int(x)] for x in ii]]

    # --- split cells into TR/TE FIRST (so gene selection can be denied the test half) ---------------------
    tr_rows, te_rows = {}, {}
    for d in drugs:
        ii = drug_idx[d]
        if args.protocol == "strict":
            ii = ii[prng.permutation(len(ii))]      # kill the file-order/well confound
        h = len(ii) // 2
        tr_rows[d], te_rows[d] = ii[:h], ii[h:2 * h]

    if args.protocol == "strict":
        # HVGs from TRAIN cells + controls ONLY. The test half never participates in feature selection.
        pooled = np.vstack([getX(tr_rows[d]) for d in drugs] + [getX(ctrl_ii)])
    else:
        pooled = np.vstack([getX(drug_idx[d]) for d in all_drugs])   # legacy: leaks the test half
    gsel = np.argsort(-pooled.var(0))[: args.dim]

    Xc = getX(ctrl_ii)[:, gsel]; hc = len(Xc) // 2
    ctrl_tr, ctrl_te = Xc[:hc], Xc[hc:]   # controls available to ALL arms (unperturbed; always obtainable)

    TR, TE = {}, {}
    for d in drugs:
        TR[d] = getX(tr_rows[d])[:, gsel]
        TE[d] = getX(te_rows[d])[:, gsel]

    # METRIC objects (real-data, model-independent): DEG weights from full train half; truth deltas self-ref.
    W = {}
    for d in drugs:
        rest = np.vstack([TR[o] for o in drugs if o != d])
        W[d] = E.deg_weights(np.nan_to_num(vsrest_t(TR[d], rest), nan=0.0))
    DT = self_referenced_deltas({d: TE[d].mean(0) for d in drugs})

    # STATE's predicted cells (teacher supervision). No real perturbed cells are used to build these.
    import anndata as ad
    S = ad.read_h5ad(args.state_sim)
    sx = np.asarray(S.obsm["X_hvg"], dtype=np.float32)[:, gsel]
    sp = S.obs["drugname_drugconc"].astype(str).values
    SIM = {d: sx[sp == d] for d in drugs if (sp == d).sum() >= 20}
    drugs = [d for d in drugs if d in SIM]
    print(f"[data] {len(drugs)} drugs | teacher cells/drug ~{np.median([len(SIM[d]) for d in drugs]):.0f} "
          f"| real train cells/drug {len(TR[drugs[0]])}", flush=True)

    # NULL TEACHER (see apply_null_teacher). SIM_TRUE is kept so the REFERENCE arms cannot move under the
    # ablation: `STATE_zeroshot` is defined in the module docstring as "the teacher's own predictions
    # (reference)", and a reference that silently becomes the WRONG drug's teacher makes the null run's
    # summary.json non-comparable with the real run's (it would read 0.342 -> -0.08 and look like a corrupt
    # sim file). The deranged teacher is still worth scoring -- it is the direct leakage diagnostic, "how much
    # does the wrong drug's prediction tell you about this drug" -- so it is reported SEPARATELY.
    SIM_TRUE = SIM
    SIM = apply_null_teacher(SIM, drugs, args.null_teacher, args.seed)

    # ===== RUN-LEVEL VALIDATION GATE =========================================================================
    # Decided ONCE, before any training, over every arm the run will build. Best-val selection PROTECTS an arm
    # from overfitting; per-call fallback would hand that protection to `distilled` (300 teacher cells) and deny
    # it to `fromscratch_8` (8 real cells -- unvalidatable by construction) and to `distilled_plus_8` (whose
    # 8-cell cloud kills validation for its teacher cloud too). At a generous --steps ceiling the unprotected
    # arms are precisely the ones that run to R2_w = -20.03 -- and they are the REAL-CELL arms, so the bias
    # inflates N* in the teacher's favour. Mixing protected and unprotected arms in one N* is not a fallback,
    # it is a confound; the run must choose a policy explicitly.
    n_sim = min(len(SIM[d]) for d in drugs)
    n_real = {N: min(N, min(len(TR[d]) for d in drugs)) for N in Ns}
    arm_clouds = {"distilled": [n_sim]}
    for N in Ns:
        arm_clouds[f"fromscratch_{N}"] = [n_real[N]]
        arm_clouds[f"distilled_plus_{N}"] = [n_sim, n_real[N]]
    ok, bad_arms = val_feasibility(arm_clouds, args.val_frac)
    if not ok:
        detail = ", ".join(f"{a} (clouds {arm_clouds[a]})" for a in bad_arms)
        if args.val_policy == "strict":
            raise SystemExit(
                f"\n[val gate] --val_frac {args.val_frac} cannot validate {len(bad_arms)}/{len(arm_clouds)} "
                f"arms: {detail}.\n  Every cloud needs >= {MIN_VAL} cells on BOTH sides of the split. Running "
                f"anyway would early-stop `distilled` while letting the small-N REAL-cell arms overfit for the "
                f"whole {args.steps}-step ceiling, which INFLATES N* in the teacher's favour.\n  Choose one:\n"
                f"    * --Ns with every N >= {int(np.ceil(MIN_VAL / min(args.val_frac, 1 - args.val_frac)))} "
                f"(so both sides of the split clear MIN_VAL={MIN_VAL}), or\n"
                f"    * --val_policy run_off  (fixed budget for EVERY arm -- uniform, hence fair), or\n"
                f"    * --val_policy per_arm  (diagnostics only; the run is marked CONFOUNDED on disk).")
        if args.val_policy == "run_off":
            print(f"\n[val gate] {len(bad_arms)} arms cannot be validated ({detail}).\n"
                  f"  --val_policy run_off => VALIDATION IS OFF FOR THE WHOLE RUN. Every arm gets the same fixed "
                  f"{args.steps}-step budget and the final checkpoint, so the arms stay comparable -- but this is "
                  f"a FIXED-BUDGET run, not a converged one, and --steps is now a confound again.", flush=True)
            args.val_frac = 0.0
        else:
            print(f"\n[val gate] *** CONFOUNDED RUN (--val_policy per_arm) *** {len(bad_arms)} arms get NO "
                  f"early stopping while the rest do: {detail}.\n  N* FROM THIS RUN IS NOT REPORTABLE: the "
                  f"unprotected arms are the small-N real-cell ones, so they overfit and N* is biased UP.",
                  flush=True)
    elif args.val_frac > 0:
        n_drop = {N: int(round(n_real[N] * args.val_frac)) for N in Ns}
        print(f"[val gate] every arm validatable at --val_frac {args.val_frac} (MIN_VAL={MIN_VAL}). NOTE: the "
              f"real-cell arms hold OUT part of their budget, so `fromscratch_N`/`distilled_plus_N` TRAIN on "
              f"{ {N: n_real[N] - n_drop[N] for N in Ns} } cells, not {Ns} -- N is the cells you PAID for, some "
              f"of which buy model selection. Read N* on that axis.", flush=True)
    unvalidated = bad_arms if (not ok and args.val_policy == "per_arm") else []

    # Where each arm's best-validation checkpoint actually landed -- recorded PER ARM, because the arms peak at
    # wildly different steps (8 real cells overfit in a few hundred; 300 teacher cells take thousands) and a
    # median pooled over all of them describes no arm at all. Arms that never validated contribute NOTHING: the
    # old code defaulted them to `args.steps` via getattr, which counted them as "peaked AT the ceiling" and so
    # manufactured a spurious "=> still under-trained; raise --steps" verdict out of arms that were never
    # measured. Report only what was measured.
    BEST_STEP = {}
    EMIT_PRED = {}   # {drug: predicted CELLS} for --emit_arm; only populated when --emit_adata is set
    preds = {m: {} for m in ["STATE_zeroshot", "mean_baseline", "distilled"]}
    if args.null_teacher != "none":
        preds["STATE_zeroshot_null"] = {}   # leakage diagnostic: the NULL teacher's own predictions
    for N in Ns:
        preds[f"fromscratch_{N}"] = {}
        preds[f"distilled_plus_{N}"] = {}

    for d in drugs:
        n_eval = len(TE[d])
        preds["STATE_zeroshot"][d] = SIM_TRUE[d].mean(0)         # reference: ALWAYS the real teacher
        if args.null_teacher != "none":
            preds["STATE_zeroshot_null"][d] = SIM[d].mean(0)     # how good is the WRONG drug's teacher?
        preds["mean_baseline"][d] = np.zeros(args.dim, dtype=np.float64)  # zero delta by construction
        cte = torch.tensor(ctrl_te[rng.integers(0, len(ctrl_te), size=n_eval)], device=device)

        def gen(targets, arm):
            G = train_student(targets, ctrl_tr, args.dim, args.steps, args.bs, device, args.seed, args.hidden,
                              arch=args.student_arch, val_frac=args.val_frac,
                              eval_every=args.eval_every, lr=args.lr, kd_space=args.kd_space)
            if hasattr(G, "_best_step"):        # absent <=> this arm was NOT validated; do not invent a step
                BEST_STEP.setdefault(arm, []).append(G._best_step)
            with torch.no_grad():
                cells = G(cte, 0).cpu().numpy().astype(np.float32)
            # Keep the CELLS (not just their mean) for the arm we will hand to cell-eval. Everything else keeps
            # only the mean, as before -- so memory is unchanged for every run that does not use --emit_adata.
            if args.emit_adata and arm == args.emit_arm:
                EMIT_PRED[d] = cells
            return cells.astype(np.float64).mean(0)

        preds["distilled"][d] = gen([SIM[d]], "distilled")          # teacher only, ZERO real perturbed cells
        for N in Ns:
            tr = TR[d]
            sub = tr if len(tr) <= N else tr[rng.choice(len(tr), N, replace=False)]
            preds[f"fromscratch_{N}"][d] = gen([sub], f"fromscratch_{N}")             # real only
            preds[f"distilled_plus_{N}"][d] = gen([SIM[d], sub], f"distilled_plus_{N}")  # both
        print(f"  done {d[:28]}", flush=True)

    # ---- cell-eval export: the student's cells + the REAL held-out cells, same drugs, same test set -------
    # ⛔ THE EMIT BUG (6ee). `EMIT_PRED[d]` was populated ONLY inside `gen()`, which runs only for TRAINED arms.
    # `STATE_zeroshot` and `mean_baseline` are assigned directly and never pass through `gen()` -- so
    # `--emit_arm STATE_zeroshot` silently wrote an adata containing ONLY CONTROL CELLS (1 "perturbation"),
    # cell-eval's DE step returned an EMPTY frame, and it died with `KeyError: 'p_value'`. **The teacher and the
    # floor -- the two REFERENCE arms -- could never be scored.** Populate them here from their own cells.
    if args.emit_adata and not EMIT_PRED:
        if args.emit_arm == "STATE_zeroshot":
            for d in drugs:
                EMIT_PRED[d] = SIM_TRUE[d][:min(len(SIM_TRUE[d]), len(TE[d]))].astype(np.float32)
        elif args.emit_arm == "mean_baseline":
            for d in drugs:   # zero delta == predict the control cells themselves
                EMIT_PRED[d] = ctrl_te[rng.integers(0, len(ctrl_te), size=len(TE[d]))].astype(np.float32)
        else:
            raise SystemExit(f"--emit_arm {args.emit_arm!r} produced no cells and is not a reference arm. "
                             f"Refusing to write an adata with no perturbations (6ee).")

    if args.emit_adata:
        import anndata as ad
        os.makedirs(args.emit_adata, exist_ok=True)
        ctrl_name = CONTROL
        Xp, Xr, pp, pr = [], [], [], []
        for d in drugs:
            if d not in EMIT_PRED:
                continue
            Xp.append(_lk.clip_to_celleval_range(EMIT_PRED[d], f'{args.emit_arm}/pred'));  pp += [d] * len(EMIT_PRED[d])
            Xr.append(TE[d]);         pr += [d] * len(TE[d])       # the REAL held-out half -- what we score on
        # cell-eval REQUIRES the control perturbation to be present in BOTH adatas (it computes deltas against
        # it). We supply the same held-out control cells to both sides -- the student does not predict controls,
        # so using the real ones for both is the only honest choice, and it makes the delta reference identical.
        Xp.append(ctrl_te); pp += [ctrl_name] * len(ctrl_te)
        Xr.append(ctrl_te); pr += [ctrl_name] * len(ctrl_te)
        gnames = [f"g{i}" for i in range(args.dim)]
        for X, pert, tag in ((Xp, pp, "pred"), (Xr, pr, "real")):
            A = ad.AnnData(X=np.vstack(X).astype(np.float32))
            A.var_names = gnames
            A.obs["drugname_drugconc"] = pert
            A.obs["cell_name"] = args.line
            A.write_h5ad(os.path.join(args.emit_adata, f"adata_{tag}.h5ad"))
        print(f"[cell-eval] wrote adata_pred/adata_real for arm={args.emit_arm} "
              f"({len(drugs)} drugs, control={ctrl_name!r}) -> {args.emit_adata}", flush=True)

    rows = []
    for m, pm in preds.items():
        if m == "mean_baseline":
            DP = {d: np.zeros(args.dim) for d in drugs}
        else:
            DP = self_referenced_deltas(pm)                          # each predictor in its OWN frame
        for d in drugs:
            rows.append({"drug": d, "method": m,
                         "r2_w": E.r2_w(DT[d], DP[d], W[d]),
                         "wmse": E.wmse_metric(DT[d], DP[d], W[d])})

    med = lambda m: float(np.nanmedian([r["r2_w"] for r in rows if r["method"] == m]))
    with open(os.path.join(args.out, "per_drug.csv"), "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["drug", "method", "r2_w", "wmse"]); w_.writeheader()
        for r in rows:
            w_.writerow(r)
    summary = {m: med(m) for m in preds}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        # PROVENANCE: without `null_teacher`/`student_arch`/`seed` on disk, a summary.json from a NULL run is
        # indistinguishable from the real one -- and the sbatch TAGs key only on arch/steps/seed, so a null
        # sweep would silently overwrite the 6cd headline. Never report a number you cannot trace back.
        # `val_*` and `unvalidated_arms` belong here for the same reason `null_teacher` does: a CONFOUNDED
        # per_arm run and a clean one are otherwise indistinguishable on disk, and this one produces an N*.
        #
        # `plate` / `plate_filter` are here for the SAME reason, and it is the sharpest instance of it (6dw).
        # The filter does not merely drop cells: it changes the DRUG POPULATION (c26 C32: 1,119 eligible drugs
        # pooled -> 94 on plate10), and the 30 drugs drawn at a given seed overlap the pooled run's 30 by 1/30.
        # The teacher reads +0.87 pooled and +0.57 on plate10 -- so a filtered and a pooled summary.json differ
        # by ~0.30 R2_w while carrying IDENTICAL provenance, and both sbatch scripts SKIP any arm whose
        # summary.json already exists. An unlabelled result is therefore a live footgun: one pre-filter run left
        # in the output root silently becomes the paper's number.
        json.dump({"line": args.line, "plate": os.path.abspath(args.plate), "plate_filter": args.plate_filter,
                   "dim": args.dim, "n_drugs": len(drugs), "steps": args.steps,
                   "Ns": Ns, "null_teacher": args.null_teacher, "student_arch": args.student_arch,
                   "seed": args.seed, "val_frac": args.val_frac, "eval_every": args.eval_every,
                   "lr": args.lr, "val_policy": args.val_policy, "unvalidated_arms": unvalidated,
                   "n_star_reportable": not unvalidated, "median_r2_w": summary}, fh, indent=2)

    # ONLY meaningful when validation actually ran, and only PER ARM. Pooling every arm's best step into one
    # median describes no arm (8 real cells overfit in a few hundred steps; 300 teacher cells peak thousands
    # later), and arms that never validated are omitted entirely rather than counted as "peaked at the ceiling".
    if BEST_STEP and args.val_frac > 0:
        print(f"\n[convergence] where each arm's best-val checkpoint landed (ceiling {args.steps}):", flush=True)
        for arm in ["distilled"] + [f"{p}_{N}" for N in Ns for p in ("fromscratch", "distilled_plus")]:
            if arm not in BEST_STEP:
                print(f"  {arm:>20}  NOT VALIDATED (cloud < 2*MIN_VAL) -- final checkpoint, unprotected")
                continue
            a = np.array(BEST_STEP[arm], dtype=float)
            at_ceil = 100 * float(np.mean(a >= 0.95 * args.steps))
            flag = "  <-- AT THE CEILING: still under-trained, raise --steps" if at_ceil >= 50 else ""
            print(f"  {arm:>20}  median {np.median(a):>6.0f}  (p10 {np.percentile(a, 10):>6.0f}, "
                  f"p90 {np.percentile(a, 90):>6.0f})  {at_ceil:3.0f}% at ceiling{flag}")
        if unvalidated:
            print(f"  *** {len(unvalidated)} arms above were NOT validated -- N* from this run is NOT "
                  f"reportable (see --val_policy). ***", flush=True)
    dis, mb, st = med("distilled"), med("mean_baseline"), med("STATE_zeroshot")
    print(f"\n==== M5: identical students, different supervision ({len(drugs)} drugs, d={args.dim}) "
          f"[null_teacher={args.null_teacher}] ====")
    print(f"  STATE_zeroshot (teacher, 0 real cells)   R2_w = {st:+.3f}")
    if args.null_teacher != "none":
        print(f"  STATE_zeroshot_NULL ({args.null_teacher} teacher)     R2_w = {med('STATE_zeroshot_null'):+.3f}"
              f"   <-- LEAKAGE CHECK: if this is anywhere near the real teacher, the null is WEAK and no "
              f"conclusion can be drawn from this run.")
    print(f"  distilled      (student, 0 real cells)   R2_w = {dis:+.3f}")
    print(f"  mean_baseline                            R2_w = {mb:+.3f}\n")
    print(f"{'N real cells':>13} {'fromscratch':>12} {'distilled+N':>13} {'fs vs distilled':>16}")
    star = None
    for N in Ns:
        fs, dp = med(f"fromscratch_{N}"), med(f"distilled_plus_{N}")
        print(f"{N:>13} {fs:+12.3f} {dp:+13.3f} {fs - dis:+16.3f}")
        if star is None and fs >= dis:
            star = N
    print(f"\n[M5] N* (real cells that match the distilled student) = {star if star else '>' + str(Ns[-1])}")
    print("  => the FM's pretraining is worth ~N* real perturbed cells of the target line.")
    print("  => distillation pays below N*; above N*, collect cells instead.")
    print("  Also check: does distilled_plus_N beat BOTH? -> the teacher adds value on top of data.")
    print(f"[done] wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
