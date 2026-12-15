"""M2b: the method retry with an EXPRESSIVE, ON-MANIFOLD generator.

M2's generator mapped Gaussian noise -> cell, so it had to invent realistic single-cell marginals
(sparsity/zero-inflation/skew) from scratch in up to 2000-d from a few hundred cells. It couldn't:
c2st=1.00 for EVERY loss, so the loss was never the binding constraint and energy-vs-critic was not
actually being tested.

Fix: a RESIDUAL generator off real control cells -- G(ctrl, noise) = ctrl + MLP([ctrl, noise]) -- which
is exactly what STATE (predict_residual=True) and set_distill's `SetStudent` do. Its output starts ON
the data manifold with real marginals, so the untrained generator sits at the identity baseline
(c2st ~= 0.75, from M1a) rather than 1.00, and the LOSS decides whether we move toward 0.5.

We reuse the audited `set_distill.model.SetStudent` (n_perts=1) as the generator and
`set_distill.energy.energy_distance_torch` as the fixed-kernel loss, and score with
`experiments.metrics.full_battery` against HELD-OUT real perturbed cells.

Arms per drug x dim:
  * identity       : control cells unchanged                       (the generator's starting point)
  * energy         : residual G trained under energy distance      (the fixed-kernel object STATE uses)
  * critic_onpol   : residual G trained under a spectral-norm hinge critic retrained on G's CURRENT samples
  * critic_offpol  : same critic, trained once on the initial G samples then FROZEN   (on-policy ablation)

WIN CONDITION for the method (T1'): critic_onpol reaches LOWER c2st than energy (closer to 0.5) with
spread_ratio nearer 1 -- i.e. the learned critic captures marginal shape the fixed kernel is blind to.
If both losses land at the identity baseline, the loss is not the lever and the method is dead.

Usage: <tx1-python> m2b_residual_generator.py --line C32 --n_drugs 6 --dims 50,500,2000 --steps 3000
"""
from __future__ import annotations
import argparse, csv, json, os, sys
import numpy as np
import h5py
import torch
import torch.nn as nn
import ot  # POT: official max-sliced Wasserstein

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "set_distill"))
import metrics as M  # noqa: E402
from energy import energy_distance_torch  # noqa: E402
from model import SetStudent  # noqa: E402  (residual generator: ctrl + MLP([ctrl,emb,noise]))
from m1_drug_blindness import _cat_codes, _read_rows, CONTROL, PLATE_DIR  # noqa: E402


def marginal_w1(X: np.ndarray, Y: np.ndarray) -> float:
    """Mean per-dimension 1-D Wasserstein-1 distance between the marginals of X and Y.

    THE NON-ADVERSARIAL REFEREE. c2st is trained-against by the critic arm (a generator optimised to
    fool a classifier is trivially favoured by a classifier-based metric), and energy_excess is
    trained-against by the energy arm. This metric is optimised DIRECTLY by neither, and it measures
    exactly the quantity M1a showed energy is blind to: per-gene marginal SHAPE. For equal sample
    sizes W1 = mean |sorted(x) - sorted(y)|. Lower is better; 0 = identical marginals.
    """
    n = min(len(X), len(Y))
    Xs = np.sort(X[:n], axis=0); Ys = np.sort(Y[:n], axis=0)
    return float(np.abs(Xs - Ys).mean())


class Critic(nn.Module):
    """Spectral-normalised MLP critic (hinge / Wasserstein-flavoured) -- stable in high-d."""
    def __init__(self, d, h=512):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(sn(nn.Linear(d, h)), nn.LeakyReLU(0.2),
                                 sn(nn.Linear(h, h)), nn.LeakyReLU(0.2), sn(nn.Linear(h, 1)))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _gen(G, ctrl_pool, n, device, rng):
    """Sample n control cells and push them through the residual generator."""
    idx = rng.integers(0, len(ctrl_pool), size=n)
    c = torch.tensor(ctrl_pool[idx], device=device)
    return G(c, 0)


def axis_max_sliced(X: torch.Tensor, Y: torch.Tensor, lam: float = 1.0, n_proj: int = 128) -> torch.Tensor:
    """Axis-aligned (per-gene) squared-W2 + max-sliced W2 between equal-size clouds X,Y (n,d).

        L = (1/d) sum_g W2^2(X_.g, Y_.g)  +  lam * max_{||theta||=1} W2^2(theta^T X, theta^T Y)

    WHY NOT RANDOM LINEAR SLICES: by Diaconis-Freedman, random linear projections of high-dimensional data
    are approximately GAUSSIAN, which re-imports exactly the mean+variance-only sensitivity that makes the
    energy/MMD kernel weak (Zhu & Shao, Bernoulli 2021). So we slice on the GENE AXES (where the
    non-Gaussian, zero-inflated marginal shape actually lives) and add a max-sliced term (Deshpande et al.,
    CVPR 2019) so covariance/joint directions are not ignored. For equal n, 1-D W2^2 is the closed form
    mean (sorted(x) - sorted(y))^2. The max-sliced term reuses POT's official implementation.

    NOTE ON ADJUDICATION: the axis term is functionally the `marginal_w1` referee, so this arm must NOT be
    judged by W1 (that would be circular). Judge it on held-out c2st / cov_bures.
    """
    xs, _ = X.sort(dim=0)
    ys, _ = Y.sort(dim=0)
    axis = (xs - ys).pow(2).mean()
    ms = ot.max_sliced_wasserstein_distance(X, Y, n_projections=n_proj, p=2)
    return axis + lam * ms.pow(2)


def train_sliced(target, ctrl_pool, d, steps, bs, device, seed, hidden, n_proj=128):
    """Residual generator trained under axis-aligned + max-sliced W2 -- the loss that SEES marginal shape."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    T = torch.tensor(target, device=device)
    G = SetStudent(n_perts=1, dim=d, hidden=hidden).to(device)
    opt = torch.optim.Adam(G.parameters(), lr=1e-3)
    for _ in range(steps):
        j = torch.randint(0, len(T), (bs,), device=device)
        loss = axis_max_sliced(_gen(G, ctrl_pool, bs, device, rng), T[j], n_proj=n_proj)
        opt.zero_grad(); loss.backward(); opt.step()
    return G


def train_energy(target, ctrl_pool, d, steps, bs, device, seed, hidden):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    T = torch.tensor(target, device=device)
    G = SetStudent(n_perts=1, dim=d, hidden=hidden).to(device)
    opt = torch.optim.Adam(G.parameters(), lr=1e-3)
    for _ in range(steps):
        j = torch.randint(0, len(T), (bs,), device=device)
        loss = energy_distance_torch(_gen(G, ctrl_pool, bs, device, rng), T[j])
        opt.zero_grad(); loss.backward(); opt.step()
    return G


def train_critic(target, ctrl_pool, d, steps, bs, device, seed, hidden, onpolicy=True, d_steps=2):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    T = torch.tensor(target, device=device)
    G = SetStudent(n_perts=1, dim=d, hidden=hidden).to(device)
    D = Critic(d).to(device)
    og = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.9), weight_decay=1e-4)
    od = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.9))
    lo = T.min(0).values.detach(); hi = T.max(0).values.detach()
    range_pen = lambda x: (torch.relu(lo - x) + torch.relu(x - hi)).pow(2).sum(1).mean()

    if not onpolicy:   # ablation: critic sees ONLY the initial (identity-like) generator, then frozen
        with torch.no_grad():
            fake0 = torch.cat([_gen(G, ctrl_pool, bs, device, rng) for _ in range(40)], 0)
        for _ in range(steps):
            i = torch.randint(0, len(T), (bs,), device=device); j = torch.randint(0, len(fake0), (bs,), device=device)
            ld = torch.relu(1 - D(T[i])).mean() + torch.relu(1 + D(fake0[j])).mean()
            od.zero_grad(); ld.backward(); od.step()
        for p in D.parameters():
            p.requires_grad_(False)

    for _ in range(steps):
        if onpolicy:
            for _ in range(d_steps):
                with torch.no_grad():
                    fake = _gen(G, ctrl_pool, bs, device, rng)
                i = torch.randint(0, len(T), (bs,), device=device)
                ld = torch.relu(1 - D(T[i])).mean() + torch.relu(1 + D(fake)).mean()
                od.zero_grad(); ld.backward(); od.step()
        gs = _gen(G, ctrl_pool, bs, device, rng)
        lg = -D(gs).mean() + 10.0 * range_pen(gs)
        og.zero_grad(); lg.backward(); og.step()
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", default=os.path.join(PLATE_DIR, "holdout_plate10.h5"))
    ap.add_argument("--line", default="C32")
    ap.add_argument("--n_drugs", type=int, default=6)
    ap.add_argument("--min_cells", type=int, default=400)
    ap.add_argument("--n_cells", type=int, default=800)
    ap.add_argument("--n_ctrl", type=int, default=2000)
    ap.add_argument("--dims", default="50,500,2000")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="energy,sliced,critic_onpol,critic_offpol",
                    help="comma list of training arms to run (identity always included)")
    ap.add_argument("--out", default=os.environ.get("SCD_REPO", ".") + "/experiments/results_m2b")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}", flush=True)
    rng = np.random.default_rng(args.seed)
    dims = [int(x) for x in args.dims.split(",")]
    want_arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    f = h5py.File(args.plate, "r")
    cn_cats, cn_codes = _cat_codes(f, "cell_name")
    dg_cats, dg_codes = _cat_codes(f, "drugname_drugconc")
    lc = cn_cats.index(args.line); line_mask = cn_codes == lc
    ctrl_code = dg_cats.index(CONTROL)
    drug_idx = {}
    for dci, dname in enumerate(dg_cats):
        if dname == CONTROL:
            continue
        ii = np.where(line_mask & (dg_codes == dci))[0]
        if len(ii) >= args.min_cells:
            drug_idx[dname] = ii[:args.n_cells]
    drugs = list(drug_idx)[: args.n_drugs] if args.n_drugs > 0 else list(drug_idx)
    ctrl_ii = np.where(line_mask & (dg_codes == ctrl_code))[0]
    ctrl_ii = ctrl_ii if len(ctrl_ii) <= args.n_ctrl else np.sort(rng.choice(ctrl_ii, args.n_ctrl, replace=False))

    Xh = f["obsm"]["X_hvg"]
    need = np.unique(np.concatenate([ctrl_ii] + [drug_idx[d] for d in drugs]))
    block = _read_rows(Xh, need).astype(np.float32)
    pos = {int(g): k for k, g in enumerate(need)}
    getX = lambda ii: block[[pos[int(x)] for x in ii]]
    Xctrl = getX(ctrl_ii)
    hc = len(Xctrl) // 2
    ctrl_tr, ctrl_te = Xctrl[:hc], Xctrl[hc:]      # disjoint control pools for train vs generation

    rows = []
    for dname in drugs:
        X = getX(drug_idx[dname])
        gene_order = np.argsort(-X.var(0))
        h = len(X) // 2
        for dd in dims:
            g = gene_order[:dd]
            tr = np.ascontiguousarray(X[:h][:, g]); te = np.ascontiguousarray(X[h:2 * h][:, g])
            ctr = np.ascontiguousarray(ctrl_tr[:, g]); cte = np.ascontiguousarray(ctrl_te[:, g])
            n = len(te)
            arms = {}
            # identity: the generator's untrained starting point (control cells unchanged)
            arms["identity"] = cte[rng.integers(0, len(cte), size=n)]
            trainers = {
                "energy": lambda: train_energy(tr, ctr, dd, args.steps, args.bs, device, args.seed, args.hidden),
                "sliced": lambda: train_sliced(tr, ctr, dd, args.steps, args.bs, device, args.seed, args.hidden),
                "critic_onpol": lambda: train_critic(tr, ctr, dd, args.steps, args.bs, device, args.seed, args.hidden, True),
                "critic_offpol": lambda: train_critic(tr, ctr, dd, args.steps, args.bs, device, args.seed, args.hidden, False),
            }
            for mname in [a for a in want_arms if a in trainers]:
                G = trainers[mname]()
                with torch.no_grad():
                    arms[mname] = _gen(G, cte, n, device, np.random.default_rng(args.seed)).cpu().numpy()
            for mname, samp in arms.items():
                s64 = np.asarray(samp, np.float64)
                b = M.full_battery(s64, te.astype(np.float64))
                b["marginal_w1"] = marginal_w1(s64, te.astype(np.float64))   # non-adversarial referee
                b.update({"drug": dname, "dim": dd, "method": mname})
                rows.append(b)
            got = {m: (next(r["c2st_auc"] for r in rows if r["drug"] == dname and r["dim"] == dd and r["method"] == m),
                       next(r["spread_ratio"] for r in rows if r["drug"] == dname and r["dim"] == dd and r["method"] == m))
                   for m in arms}
            print(f"  {dname[:20]:20} d={dd:5d} " + " ".join(f"{m}:c2st={v[0]:.3f},sp={v[1]:.2f}" for m, v in got.items()), flush=True)

    keys = ["energy_excess", "mmd_rbf", "c2st_auc", "cov_bures", "spread_ratio", "marginal_w1"]
    names = ["identity"] + [a for a in ["energy", "sliced", "critic_onpol", "critic_offpol"] if a in want_arms]
    agg = {}
    for dd in dims:
        agg[dd] = {}
        for m in names:
            sub = [r for r in rows if r["dim"] == dd and r["method"] == m]
            if sub:
                agg[dd][m] = {k: float(np.nanmean([r[k] for r in sub])) for k in keys}
    with open(os.path.join(args.out, "per_drug.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["drug", "dim", "method"] + keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in ["drug", "dim", "method"] + keys})
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"line": args.line, "n_drugs": len(drugs), "dims": dims, "aggregate_by_dim": agg}, fh, indent=2)

    print("\n==== M2b: residual (on-manifold) generator; want c2st -> 0.5, spread -> 1 ====")
    print(f"{'dim':>6} {'method':14} {'c2st':>7} {'marg_W1':>9} {'spread':>8} {'e_excess':>9}")
    for dd in dims:
        for m in names:
            if m in agg[dd]:
                a = agg[dd][m]
                print(f"{dd:>6} {m:14} {a['c2st_auc']:7.3f} {a['marginal_w1']:9.4f} {a['spread_ratio']:8.3f} {a['energy_excess']:9.3f}")
        print()
    hi = max(dims)
    if hi in agg and {"energy", "critic_onpol", "identity"} <= set(agg[hi]):
        e, c, i0 = agg[hi]["energy"], agg[hi]["critic_onpol"], agg[hi]["identity"]
        print(f"[M2b @ d={hi}] identity c2st={i0['c2st_auc']:.3f} (start) | energy c2st={e['c2st_auc']:.3f} "
              f"sp={e['spread_ratio']:.2f} | critic_onpol c2st={c['c2st_auc']:.3f} sp={c['spread_ratio']:.2f}")
        # REFEREE = marginal_w1 (optimised directly by NEITHER loss; c2st favours the critic arm,
        # energy_excess favours the energy arm -- so neither is a fair adjudicator on its own).
        print(f"  referee marginal_W1: identity={i0['marginal_w1']:.4f} energy={e['marginal_w1']:.4f} "
              f"critic_onpol={c['marginal_w1']:.4f}  (lower = marginals match better)")
        # ADJUDICATION (avoid circularity): each arm must be judged by a metric it does NOT optimise.
        #   energy arm      -> judge by marginal_w1 and c2st   (not energy_excess)
        #   sliced arm      -> judge by c2st and cov_bures     (NOT marginal_w1: both are W1-based)
        #   critic arms     -> judge by marginal_w1            (not c2st: trained to fool classifiers)
        if "sliced" in agg[hi]:
            s_ = agg[hi]["sliced"]
            print(f"  sliced arm (judge on c2st/cov_bures, NOT W1): c2st={s_['c2st_auc']:.3f} "
                  f"cov_bures={s_['cov_bures']:.3f} spread={s_['spread_ratio']:.2f} "
                  f"| energy: c2st={e['c2st_auc']:.3f} cov_bures={e['cov_bures']:.3f}")
            if s_["c2st_auc"] < e["c2st_auc"] - 0.02 and s_["c2st_auc"] < i0["c2st_auc"]:
                print("  ** SLICED-W BEATS ENERGY on the non-optimised c2st axis AND improves on identity -> method candidate. **")
        gamed = e["marginal_w1"] > i0["marginal_w1"] and e["energy_excess"] < i0["energy_excess"]
        if gamed:
            print("  ** energy-training GAMES its own metric: energy_excess improves while the marginals get WORSE than doing nothing. **")
        win = c["marginal_w1"] < e["marginal_w1"] * 0.98
        moved = min(e["marginal_w1"], c["marginal_w1"]) < i0["marginal_w1"] * 0.98
        if win:
            print("  => GO: on-policy critic beats energy on the NON-ADVERSARIAL marginal referee -> T1' has legs.")
        elif not moved:
            print("  => DEAD: neither loss beats the identity baseline on the referee -> the loss is not the lever.")
        else:
            print("  => NO-GO for the critic: energy >= critic on the referee.")
    print(f"[done] wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
