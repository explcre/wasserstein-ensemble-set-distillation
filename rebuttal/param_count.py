"""Count the parameters stored in a trained student checkpoint, by top-level module, to settle the model sizes
quoted in the paper (3.21M vs 3.13M for state_xs). Usage: python param_count.py <checkpoint.pt> [...]"""
import sys
from collections import defaultdict

import torch


def tensors(obj, prefix=""):
    """Yield (name, tensor) for every tensor in a nested checkpoint dict, skipping optimizer state."""
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if "optim" in str(k).lower() or "sched" in str(k).lower() or "scaler" in str(k).lower():
                continue
            yield from tensors(v, f"{prefix}.{k}" if prefix else str(k))


for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    print(f"== {path}\n   top-level keys: {list(ck)[:12] if isinstance(ck, dict) else type(ck)}")
    by_root = defaultdict(int)
    for name, t in tensors(ck):
        if t.is_floating_point():
            by_root[".".join(name.split(".")[:2])] += t.numel()
    for root, n in sorted(by_root.items(), key=lambda x: -x[1]):
        print(f"   {root:60s} {n/1e6:8.4f}M")
