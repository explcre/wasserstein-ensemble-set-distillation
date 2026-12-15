"""CIFAR-100 ensemble analysis for scdistill B200 ASK-1b / 6a / 6b / 10 (cross-domain replication).

METHODOLOGY FIX (ASK 6a): singles / ensemble members use `student_latest` (FINAL-epoch,
epoch-240) checkpoints, NOT `student_best`. mdistiller's `best_acc` is max-over-epochs on
val_loader, which for CIFAR-100 IS the test set -> test-set model selection (forbidden,
EXPERIMENTS.md:11721) AND asymmetric against the pool (each single cherry-picks its own best
epoch, the pool gets one). `student_latest` = the single fixed final epoch for everyone.

Contrasts (all from student_latest):
  - single-model mean top-1
  - PREDICTION-SPACE ensemble (average post-softmax probs, argmax) at K=5 and K=11
  - CROSS-RUN WEIGHT-SOUP (average state_dicts of independent seeds -> one model)  [between-basin]
  - POOL-SIZE CURVE (ASK 6b/11): prediction-ensemble top-1 vs K in {1,2,3,5,8,11}, mean+-std
    over random K-subsets of the 11 seeds
  - WITHIN-RUN LATE-SWA (ASK 10): average epoch-200 + epoch-240 (latest) student weights within
    EACH run (same basin), eval, report mean -> the apples-to-apples weight-avg control

Headline: prediction pooling helps a lot (between-basin diversity, no alignment needed); CROSS-run
weight averaging collapses (independent inits are not basin-aligned); WITHIN-run late SWA is a tie
(same basin). The prediction-vs-weight contrast is the genuinely novel, cross-domain-replicating part.
"""
import os, sys, json, itertools, random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

WKD = os.environ.get("SCD_REPO", ".") + "/repos/WKD"
sys.path.insert(0, WKD)
from mdistiller.models import cifar_model_dict                      # authors' builder
from mdistiller.dataset.cifar100 import get_cifar100_test_transform  # authors' test preproc

DATA_ROOT = os.environ.get("SCD_REPO", ".") + "/repos/mdistiller/data"  # existing CIFAR-100
CKPT_ROOT = os.environ.get("SCD_REPO", ".") + "/cifar100_baselines"
DIR_TMPL = "wkd_f,res32x4,res8x4LOG.WANDB:True,EXPERIMENT.SEED:{s}"
OUT_DIR = os.environ.get("SCD_DATA", "data") + "/imgkd/ensemble_analysis"
SEEDS = list(range(11))          # 0..10
LOGGED_BEST = {0:76.14,1:76.26,2:76.77,3:76.34,4:76.33,5:76.22,6:75.88,
               7:76.36,8:76.30,9:76.07,10:76.64}  # student_best sanity anchor only

device = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(0)


def build_student():
    """Fresh resnet8x4 (100 classes), exactly as WKD tools/train.py builds the student."""
    return cifar_model_dict["resnet8x4"][0](num_classes=100)


def load_state(seed, which):
    """Return the student state_dict from a checkpoint file (which in
    {'student_latest','student_best','student_200','student_100'})."""
    path = os.path.join(CKPT_ROOT, DIR_TMPL.format(s=seed), which)
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def get_test_loader(batch_size=250):
    """CIFAR-100 test set (10k) with the AUTHORS' exact test transform. No augmentation."""
    tfm = get_cifar100_test_transform()
    ts = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False, transform=tfm)
    return torch.utils.data.DataLoader(ts, batch_size=batch_size, shuffle=False, num_workers=4)


@torch.no_grad()
def infer_logits(model, loader):
    model.eval().to(device)
    lg, tg = [], []
    for img, tgt in loader:
        out = model(img.float().to(device, non_blocking=True))
        logits = out[0] if isinstance(out, (tuple, list)) else out
        lg.append(logits.cpu()); tg.append(tgt)
    return torch.cat(lg), torch.cat(tg)


def top1(x, t):
    return (x.argmax(1) == t).float().mean().item() * 100.0


def average_state_dicts(states):
    """Model-soup: elementwise mean of matching tensors (floats averaged; integer buffers
    like num_batches_tracked taken from the first)."""
    avg = {}
    for k in states[0].keys():
        stack = [s[k] for s in states]
        if stack[0].is_floating_point():
            avg[k] = torch.stack([t.float() for t in stack]).mean(0).to(stack[0].dtype)
        else:
            avg[k] = stack[0].clone()
    return avg


def eval_state(state, loader, targets_ref=None):
    m = build_student(); m.load_state_dict(state)
    logits, tgt = infer_logits(m, loader)
    if targets_ref is not None:
        assert torch.equal(targets_ref, tgt)
    return logits, tgt


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    loader = get_test_loader()

    # ---- (0) SANITY: student_best reproduces logged best_acc (proves loader/preproc correct) ----
    print("== sanity: student_best vs logged best_acc ==")
    targets = None
    best_sanity = {}
    for s in SEEDS:
        logits, tgt = eval_state(load_state(s, "student_best"), loader, targets)
        targets = tgt if targets is None else targets
        best_sanity[s] = top1(logits, tgt)
        print(f"  seed {s:2d}: best-ckpt {best_sanity[s]:6.3f} vs logged {LOGGED_BEST[s]:.2f}  d={best_sanity[s]-LOGGED_BEST[s]:+.3f}")

    # ---- (1) SINGLES + softmax from student_latest (ASK 6a fix) ----
    print("\n== singles from student_latest (FINAL epoch, ASK 6a fix) ==")
    latest_states, sm, single = {}, {}, {}
    for s in SEEDS:
        st = load_state(s, "student_latest")
        latest_states[s] = st
        logits, _ = eval_state(st, loader, targets)
        single[s] = top1(logits, targets)
        sm[s] = F.softmax(logits, 1)
        print(f"  seed {s:2d}: latest {single[s]:6.3f}")
    sv = np.array([single[s] for s in SEEDS])
    single_mean, single_std = float(sv.mean()), float(sv.std(ddof=1))
    print(f"single-model mean (latest) = {single_mean:.3f} +/- {single_std:.3f} (n={len(SEEDS)})")

    def pred_ens(ks):
        return top1(torch.stack([sm[s] for s in ks]).mean(0), targets)

    def cross_soup(ks):
        logits, _ = eval_state(average_state_dicts([latest_states[s] for s in ks]), loader, targets)
        return top1(logits, targets)

    # ---- (2) MAIN TABLE at K=5, K=11 ----
    K5, K11 = SEEDS[:5], SEEDS[:11]
    pe5, pe11 = pred_ens(K5), pred_ens(K11)
    ws5, ws11 = cross_soup(K5), cross_soup(K11)

    # ---- (3) POOL-SIZE CURVE (ASK 6b/11): pred-ensemble top-1 vs K, random subsets ----
    print("\n== pool-size curve (student_latest, random K-subsets) ==")
    curve = {}
    n_sub = 25
    for K in [1, 2, 3, 5, 8, 11]:
        combos = list(itertools.combinations(SEEDS, K))
        if len(combos) > n_sub:
            combos = random.sample(combos, n_sub)
        accs = [pred_ens(list(c)) for c in combos]
        curve[K] = {"mean": float(np.mean(accs)), "std": float(np.std(accs, ddof=1) if len(accs) > 1 else 0.0),
                    "n_subsets": len(accs)}
        print(f"  K={K:2d}: {curve[K]['mean']:6.3f} +/- {curve[K]['std']:.3f}  (over {len(accs)} subsets)")

    # ---- (4) WITHIN-RUN LATE-SWA (ASK 10): avg(epoch200, epoch240) student weights per run ----
    print("\n== within-run LATE-SWA: avg(student_200, student_latest) per seed ==")
    swa_late = {}
    for s in SEEDS:
        avg = average_state_dicts([load_state(s, "student_200"), latest_states[s]])
        logits, _ = eval_state(avg, loader, targets)
        swa_late[s] = top1(logits, targets)
        print(f"  seed {s:2d}: late-SWA {swa_late[s]:6.3f}")
    swa_vals = np.array([swa_late[s] for s in SEEDS])
    swa_mean, swa_std = float(swa_vals.mean()), float(swa_vals.std(ddof=1))
    print(f"within-run late-SWA mean = {swa_mean:.3f} +/- {swa_std:.3f}")

    # ---- REPORT ----
    print("\n=== CORRECTED ENSEMBLE TABLE (all from student_latest) ===")
    print(f"{'method':<30}{'K=5':>10}{'K=11':>10}")
    print(f"{'single-model mean':<30}{single_mean:>10.3f}{single_mean:>10.3f}")
    print(f"{'prediction-ensemble':<30}{pe5:>10.3f}{pe11:>10.3f}")
    print(f"{'cross-run weight-soup':<30}{ws5:>10.3f}{ws11:>10.3f}")
    print(f"{'within-run late-SWA (mean)':<30}{swa_mean:>10.3f}{swa_mean:>10.3f}")
    print(f"\n{'delta vs single mean':<30}{'K=5':>10}{'K=11':>10}")
    print(f"{'  prediction-ensemble':<30}{pe5-single_mean:>+10.3f}{pe11-single_mean:>+10.3f}")
    print(f"{'  cross-run weight-soup':<30}{ws5-single_mean:>+10.3f}{ws11-single_mean:>+10.3f}")
    print(f"{'  within-run late-SWA':<30}{swa_mean-single_mean:>+10.3f}{swa_mean-single_mean:>+10.3f}")

    R = dict(best_sanity=best_sanity, logged_best=LOGGED_BEST,
             single_latest=single, single_mean=single_mean, single_std=single_std, n=len(SEEDS),
             pe5=pe5, pe11=pe11, ws5=ws5, ws11=ws11,
             d_pe5=pe5-single_mean, d_pe11=pe11-single_mean, d_ws5=ws5-single_mean, d_ws11=ws11-single_mean,
             pool_curve=curve, swa_late=swa_late, swa_late_mean=swa_mean, swa_late_std=swa_std,
             d_swa_late=swa_mean-single_mean)
    with open(os.path.join(OUT_DIR, "results_latest.json"), "w") as f:
        json.dump(R, f, indent=2)
    print(f"\nwrote {os.path.join(OUT_DIR, 'results_latest.json')}")


if __name__ == "__main__":
    main()
