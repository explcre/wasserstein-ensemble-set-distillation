"""E12 smoke: re-score the staged pool members on the CIFAR-100 test set through WKD's own loader.

Must reproduce Table 4 before any training is trusted: members 75.92/76.17/76.21/76.17/75.85/76.02 (final epoch)
and the softmax pool 78.48. Also reports the logit-mean pool, which is the distillation target of arm C.
Run from the staged root with WKD_ROOT and WKDPOOL_GLOB set (same environment as wkd_pool_entry.py).
Any other pool: set EXPECT_MEMBERS to its members' logged final accuracies (comma-separated, in glob order); the
verdict then checks that every member re-scores to its own training log, and the pool is reported, not checked.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wkd_pool_entry as E                                  # noqa: E402  -- reuses load_member and the env
from mdistiller.dataset.cifar100 import get_cifar100_dataloaders   # noqa: E402

_, val_loader, _ = get_cifar100_dataloaders(batch_size=64, val_batch_size=100, num_workers=4)
nets = [E.load_member(p).cuda() for p in E.MEMBERS]
correct = torch.zeros(len(nets) + 2)
n = 0
with torch.no_grad():
    for x, y, *_ in val_loader:
        x, y = x.cuda(), y.cuda()
        outs = torch.stack([m(x)[0].float() for m in nets])
        for i in range(len(nets)):
            correct[i] += (outs[i].argmax(1) == y).sum().item()
        correct[-2] += (outs.softmax(-1).mean(0).argmax(1) == y).sum().item()
        correct[-1] += (outs.mean(0).argmax(1) == y).sum().item()
        n += len(y)
acc = (100 * correct / n).tolist()
custom = os.environ.get("EXPECT_MEMBERS")
expected = [float(v) for v in custom.split(",")] if custom else [75.92, 76.17, 76.21, 76.17, 75.85, 76.02]
out = {"n_test": n, "members_files": E.MEMBERS, "members": acc[:-2], "pool_softmax": acc[-2], "pool_logit": acc[-1],
       "expected_members": expected, "expected_pool_softmax": None if custom else 78.48}
ok = n == 10000 and len(expected) == len(nets) and all(abs(a - b) < 0.02 for a, b in zip(acc[:-2], expected)) \
    and (custom or abs(acc[-2] - 78.48) < 0.02)
out["verdict"] = "POOL_EVAL_PASS" if ok else "POOL_EVAL_FAIL"
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
