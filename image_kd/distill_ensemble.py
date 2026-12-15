"""ASK-13: distil the K=11 WKD-F prediction-ensemble back into ONE fresh resnet8x4.

Hinton "distilling an ensemble" — the deployability test: does the pooled
ensemble's +2.44 top-1 gain survive compression into a single 1x-inference student?

Design:
  - POOLED TEACHER = mean-over-K softmax(logits) at T=1 of the 11 members (student_latest,
    NOT student_best; best_acc is test-set-selected and forbidden, ASK-6a). Implemented as an
    nn.Module that forwards the SAME augmented batch through all 11 members and averages the
    post-softmax probabilities. Online (not precomputed) so the teacher target matches the
    student's per-epoch RandomCrop/Flip augmentation exactly.
  - STUDENT = one fresh resnet8x4 from scratch, seed 100.
  - LOSS = CE_WEIGHT*CE(hard) + KD_WEIGHT*KL(student || pooled_prob) at T=1.
    CE_WEIGHT=1.0 (unchanged vs members' WKD-F recipe); KD_WEIGHT=1.0 (equal-weight the
    ensemble soft-target channel, standard Hinton weighting). T=1 => T^2 factor = 1.
  - Schedule/optim/augmentation IDENTICAL to the members: SGD lr=0.05 mom=0.9 wd=5e-4 nesterov,
    batch 64, 240 epochs, LR x0.1 at epochs 150/180/210, RandomCrop(32,pad4)+HFlip+Normalize.

Reuses the WKD authors' resnet8x4 builder, CIFAR-100 transforms, and eval helpers.
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

WKD = os.environ.get("SCD_REPO", ".") + "/repos/WKD"
sys.path.insert(0, WKD)
from mdistiller.models import cifar_model_dict
from mdistiller.dataset.cifar100 import (
    get_cifar100_train_transform, get_cifar100_test_transform, CIFAR100Instance,
)
from mdistiller.engine.utils import AverageMeter, accuracy

DATA_ROOT = os.path.join(WKD, "data")  # symlink -> $SCD_WORK/imgkd_nfs/data (NFS-portable)
CKPT_ROOT = os.environ.get("SCD_REPO", ".") + "/cifar100_baselines"
DIR_TMPL = "wkd_f,res32x4,res8x4LOG.WANDB:True,EXPERIMENT.SEED:{s}"
DEFAULT_MEMBER_SEEDS = list(range(11))  # seeds 0-10 (K=11)

device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    """Deterministic seeding, matching WKD tools/train.py set_seed."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_student(arch="resnet8x4"):
    """Fresh student (100 classes) from the WKD model dict. arch: resnet8x4 | resnet8x4_wide."""
    return cifar_model_dict[arch][0](num_classes=100)


class Resnet32x4Teacher(nn.Module):
    """Frozen single resnet32x4 teacher (the ORIGINAL teacher the members were distilled from).

    Used for the ASK-12 matched-inference-param reference: forward(image) -> softmax at T=1.
    """

    def __init__(self):
        super().__init__()
        net, ckpt_path = cifar_model_dict["resnet32x4"]
        self.net = net(num_classes=100)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
        self.net.load_state_dict(state)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, image):
        out = self.net(image)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        return F.softmax(logits.float(), dim=1)


def load_member(seed):
    """Load one WKD-F member from its student_latest checkpoint (final-epoch weights)."""
    path = os.path.join(CKPT_ROOT, DIR_TMPL.format(s=seed), "student_latest")
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    m = build_student()
    m.load_state_dict(state)
    return m


class PooledTeacher(nn.Module):
    """Mean-over-K post-softmax ensemble of the 11 members (frozen, eval-only).

    forward(image) -> pooled probability [B,100] = mean_k softmax(member_k(image)) at T=1.
    """

    def __init__(self, seeds):
        super().__init__()
        self.members = nn.ModuleList([load_member(s) for s in seeds])
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, image):
        probs = None
        for m in self.members:
            out = m(image)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            p = F.softmax(logits.float(), dim=1)
            probs = p if probs is None else probs + p
        return probs / len(self.members)


def ensemble_kd_loss(student_logits, pooled_prob):
    """KL(student || pooled_prob) at T=1; sum over classes, mean over batch (matches WKD KD)."""
    log_p_student = F.log_softmax(student_logits, dim=1)
    return F.kl_div(log_p_student, pooled_prob, reduction="none").sum(1).mean()


def get_loaders(batch_size):
    """Train loader (augmented, seeded shuffle) + test loader (10k, no aug), WKD transforms."""
    train_set = CIFAR100Instance(root=DATA_ROOT, train=True, download=False,
                                 transform=get_cifar100_train_transform())
    test_set = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False,
                                 transform=get_cifar100_test_transform())
    g = torch.Generator(); g.manual_seed(args_seed_holder["seed"])
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=4,
        pin_memory=True, generator=g, drop_last=False)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=250, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def adjust_lr(epoch, base_lr, stages, rate, optimizer):
    """WKD step schedule: base_lr * rate**(#stages passed). epoch is 1-indexed."""
    steps = int(np.sum(epoch > np.asarray(stages)))
    lr = base_lr * (rate ** steps) if steps > 0 else base_lr
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


@torch.no_grad()
def evaluate(model, loader):
    """CIFAR-100 test top-1/top-5 (%)."""
    model.eval()
    top1, top5 = AverageMeter(), AverageMeter()
    for img, tgt in loader:
        img = img.float().to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        out = model(img)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        a1, a5 = accuracy(logits, tgt, topk=(1, 5))
        top1.update(a1[0].item(), img.size(0)); top5.update(a5[0].item(), img.size(0))
    return top1.avg, top5.avg


args_seed_holder = {"seed": 100}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--decay-stages", type=int, nargs="+", default=[150, 180, 210])
    ap.add_argument("--decay-rate", type=float, default=0.1)
    ap.add_argument("--member-seeds", type=int, nargs="+", default=DEFAULT_MEMBER_SEEDS,
                    help="member seeds that form the pooled teacher (K = len)")
    ap.add_argument("--teacher-mode", choices=["ensemble", "resnet32x4"], default="ensemble",
                    help="ensemble = K-pooled softmax (ASK-13); resnet32x4 = single original teacher (ASK-12)")
    ap.add_argument("--student-arch", choices=["resnet8x4", "resnet8x4_wide"], default="resnet8x4",
                    help="resnet8x4 = standard student; resnet8x4_wide = 5x-param ASK-12 reference")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    args_seed_holder["seed"] = args.seed
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    K = len(args.member_seeds) if args.teacher_mode == "ensemble" else 0
    print(f"[cfg] epochs={args.epochs} seed={args.seed} teacher={args.teacher_mode} K={K} "
          f"student={args.student_arch} members={args.member_seeds} "
          f"ce_w={args.ce_weight} kd_w={args.kd_weight} T=1 lr={args.lr} out={args.out} device={device}")

    run = None
    if args.wandb:
        try:
            import wandb
            tag = (f"ask13-distill-ensemble,K{K},{args.student_arch}"
                   if args.teacher_mode == "ensemble"
                   else f"ask12-widesingle,{args.student_arch},from-resnet32x4")
            run = wandb.init(project="cifar100_baselines", name=f"{tag},seed{args.seed}",
                             tags=[args.teacher_mode, args.student_arch, f"K{K}"], config=vars(args))
        except Exception as e:
            print(f"[wandb] disabled: {e}")

    train_loader, test_loader = get_loaders(args.batch_size)
    if args.teacher_mode == "ensemble":
        teacher = PooledTeacher(args.member_seeds).to(device)
    else:
        teacher = Resnet32x4Teacher().to(device)
    student = build_student(args.student_arch).to(device)
    n_params = sum(p.numel() for p in student.parameters()) / 1e6
    print(f"[student] arch={args.student_arch} params={n_params:.3f}M")

    # sanity: teacher test top-1 (ensemble ~78+, single resnet32x4 ~79.4)
    t1, t5 = evaluate(teacher, test_loader)
    print(f"[teacher] {args.teacher_mode} test top-1={t1:.3f} top-5={t5:.3f}")

    optimizer = torch.optim.SGD(student.parameters(), lr=args.lr,
                                momentum=args.momentum, weight_decay=args.wd, nesterov=True)

    best_latest = {"epoch": 0, "test_top1": 0.0}
    for epoch in range(1, args.epochs + 1):
        lr = adjust_lr(epoch, args.lr, args.decay_stages, args.decay_rate, optimizer)
        student.train()
        m_loss, m_ce, m_kd, m_top1 = (AverageMeter() for _ in range(4))
        t0 = time.time()
        for img, tgt in train_loader:
            img = img.float().to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            pooled = teacher(img)  # [B,100] probs, no grad
            out = student(img)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss_ce = args.ce_weight * F.cross_entropy(logits, tgt)
            loss_kd = args.kd_weight * ensemble_kd_loss(logits, pooled)
            loss = loss_ce + loss_kd
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = img.size(0)
            a1, _ = accuracy(logits, tgt, topk=(1, 5))
            m_loss.update(loss.item(), bs); m_ce.update(loss_ce.item(), bs)
            m_kd.update(loss_kd.item(), bs); m_top1.update(a1[0].item(), bs)

        test_top1, test_top5 = evaluate(student, test_loader)
        dt = time.time() - t0
        if not np.isfinite(m_loss.avg):
            raise RuntimeError(f"NaN/Inf loss at epoch {epoch}")
        print(f"[e{epoch:3d}] lr={lr:.4f} loss={m_loss.avg:.4f} ce={m_ce.avg:.4f} "
              f"kd={m_kd.avg:.4f} tr_top1={m_top1.avg:.3f} | test_top1={test_top1:.3f} "
              f"test_top5={test_top5:.3f} ({dt:.0f}s)", flush=True)
        if run is not None:
            run.log({"epoch": epoch, "lr": lr, "train_loss": m_loss.avg,
                     "train_loss_ce": m_ce.avg, "train_loss_kd": m_kd.avg,
                     "train_top1": m_top1.avg, "test_top1": test_top1,
                     "test_top5": test_top5})

        # ASK-6a: report on student_latest (final epoch), never test-selected best.
        torch.save({"model": student.state_dict()}, os.path.join(args.out, "student_latest"))
        best_latest = {"epoch": epoch, "test_top1": test_top1, "test_top5": test_top5}

    final = {"pooled_teacher_top1": t1, "pooled_teacher_top5": t5,
             "student_latest_top1": best_latest["test_top1"],
             "student_latest_top5": best_latest["test_top5"],
             "epochs": args.epochs, "seed": args.seed, "K": K,
             "teacher_mode": args.teacher_mode, "student_arch": args.student_arch,
             "student_params_M": n_params, "member_seeds": list(args.member_seeds),
             "ce_weight": args.ce_weight, "kd_weight": args.kd_weight, "temperature": 1.0}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[done] student_latest top-1={final['student_latest_top1']:.3f} "
          f"pooled_teacher top-1={final['pooled_teacher_top1']:.3f}")
    print(f"[done] wrote {os.path.join(args.out, 'result.json')}")
    if run is not None:
        run.summary["student_latest_top1"] = final["student_latest_top1"]
        run.summary["pooled_teacher_top1"] = final["pooled_teacher_top1"]
        run.finish()


if __name__ == "__main__":
    main()
