"""Data pipeline: STATE teacher predictions -> PCA-50 latent sets per perturbation.

Loads the released ST-HVG-Replogle RPE1 eval (adata_pred = STATE's predicted perturbed
cells, adata_real = ground truth; obs['gene'] is the perturbation, 'non-targeting' = control),
fits a PCA-50 on the REAL control cells, and projects every cell into that 50-d latent. All
distillation/eval then happens in the shared PCA-50 space so energy distances are stable.

Results are cached to an npz under `$SCD_DATA` so repeated runs are instant.
"""
from __future__ import annotations
import os
import numpy as np

CKPT = (os.environ.get("SCD_DATA", "data") + "/scdistill_ckpts/ST-HVG-Replogle-rpe1/"
        "fewshot/rpe1/eval_best.ckpt/")
CACHE = os.environ.get("SCD_DATA", "data") + "/set_distill_cache/rpe1_pca50.npz"
CONTROL = "non-targeting"


def build_cache(n_pca: int = 50, min_cells: int = 100, seed: int = 0) -> str:
    """Fit PCA-50 on real controls and project teacher/real perturbed sets; cache to npz.

    Only perturbations with >= `min_cells` cells are kept (so per-set energy distances are
    low-variance). Stores: control latents, and for each kept pert the teacher (STATE-pred)
    and real latent clouds, concatenated with an index table.
    """
    import anndata as ad
    from sklearn.decomposition import PCA

    P = ad.read_h5ad(CKPT + "adata_pred.h5ad")
    R = ad.read_h5ad(CKPT + "adata_real.h5ad")
    assert (P.obs["gene"].values == R.obs["gene"].values).all(), "obs order must align"
    genes = P.obs["gene"].values
    Xp = np.asarray(P.X, dtype=np.float32)
    Xr = np.asarray(R.X, dtype=np.float32)

    ctrl_mask = genes == CONTROL
    ctrl_real = Xr[ctrl_mask]                       # real control cells -> input pool + PCA fit

    pca = PCA(n_components=n_pca, random_state=seed).fit(ctrl_real)
    mean_ = pca.mean_.astype(np.float32)
    comp_ = pca.components_.astype(np.float32)      # (n_pca, 2000)

    def proj(X):
        return ((X - mean_) @ comp_.T).astype(np.float32)

    ctrl_lat = proj(ctrl_real)                      # (n_ctrl, 50)

    # per-perturbation teacher (pred) and real latent clouds
    import pandas as pd
    vc = pd.Series(genes).value_counts()
    keep = [g for g in vc.index if g != CONTROL and vc[g] >= min_cells]
    keep = sorted(keep)

    teacher_lat, real_lat, offsets, names, counts = [], [], [0], [], []
    for g in keep:
        m = genes == g
        teacher_lat.append(proj(Xp[m]))
        real_lat.append(proj(Xr[m]))
        n = int(m.sum())
        counts.append(n)
        offsets.append(offsets[-1] + n)
        names.append(g)

    teacher_lat = np.concatenate(teacher_lat, 0)
    real_lat = np.concatenate(real_lat, 0)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE,
             ctrl_lat=ctrl_lat,
             teacher_lat=teacher_lat,
             real_lat=real_lat,
             offsets=np.array(offsets, dtype=np.int64),
             counts=np.array(counts, dtype=np.int64),
             names=np.array(names),
             pca_mean=mean_, pca_comp=comp_)
    return CACHE


class SetData:
    """In-memory view of the cached PCA-50 sets, with train/held-out perturbation split.

    Exposes control latents, per-pert teacher/real clouds by name, and a deterministic
    split of perturbations into train vs held-out.
    """

    def __init__(self, cache: str = CACHE, n_holdout: int = 40, seed: int = 0):
        if not os.path.exists(cache):
            build_cache()
        d = np.load(cache, allow_pickle=True)
        self.ctrl_lat = d["ctrl_lat"].astype(np.float32)
        self._tl = d["teacher_lat"].astype(np.float32)
        self._rl = d["real_lat"].astype(np.float32)
        self._off = d["offsets"]
        self.names = [str(x) for x in d["names"]]
        self.dim = self.ctrl_lat.shape[1]
        self.name2idx = {n: i for i, n in enumerate(self.names)}
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.names))
        self.holdout = sorted(self.names[i] for i in order[:n_holdout])
        self.train = sorted(self.names[i] for i in order[n_holdout:])

    def teacher(self, name: str) -> np.ndarray:
        """STATE-predicted perturbed latent cloud for a perturbation (distillation target)."""
        i = self.name2idx[name]
        return self._tl[self._off[i]:self._off[i + 1]]

    def real(self, name: str) -> np.ndarray:
        """Ground-truth perturbed latent cloud for a perturbation (held-out eval reference)."""
        i = self.name2idx[name]
        return self._rl[self._off[i]:self._off[i + 1]]

    def sample_controls(self, k: int, rng: np.random.Generator) -> np.ndarray:
        """Sample k control latents (student input pool)."""
        idx = rng.integers(0, len(self.ctrl_lat), size=k)
        return self.ctrl_lat[idx]


if __name__ == "__main__":
    path = build_cache()
    d = SetData()
    print("cache:", path)
    print("dim", d.dim, "n_perts", len(d.names),
          "train", len(d.train), "holdout", len(d.holdout))
    print("ctrl", d.ctrl_lat.shape)
    g = d.train[0]
    print("example", g, "teacher", d.teacher(g).shape, "real", d.real(g).shape)
