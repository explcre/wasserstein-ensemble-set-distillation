"""Measured inference cost of pooling: one student vs a K-member pool, on the hardware it runs on.

Cell bed: the real 3.21M `state_xs` student (`m6_state_protocol.make_student`), loaded with a real trained member, emitting
256 cells for each of the 70 evaluation perturbations (one forward per perturbation, as the trainer's emission path).
Image bed: RN8x4 (the student) over the 10,000 CIFAR-100 test images, batch 100, one network vs six; RN32x4 for reference.
Inputs are random tensors of the real shapes: timing does not depend on their values. Prints and writes a JSON.
"""
import json
import os
import sys
import time

import torch

S = os.environ.get("SCD_REPO") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the release root
sys.path[:0] = [f"{S}/experiments", f"{S}/set_distill", S]
from m6_state_protocol import make_student  # noqa: E402


def timed(fn, reps=5):
    """Median wall time of fn() in ms, after one warm-up, with device synchronisation."""
    fn()
    ts = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t))
    return sorted(ts)[len(ts) // 2]


dev = "cuda" if torch.cuda.is_available() else "cpu"
out = {"device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}

ck = os.path.join(os.environ.get("SCD_RUNS", "runs"), "beyondw_full/distilled_plus_wkdf_seed0/resume_distilled_plus_wkdf.pt")
G = make_student("state_xs", 417, 2000, 512)
G.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["best"]["state"])
G = G.to(dev).eval()
out["cell_params_M"] = sum(p.numel() for p in G.parameters()) / 1e6
cte = torch.rand(256, 2000, device=dev)


def emit(K):
    with torch.no_grad():
        for _ in range(K):
            for p in range(70):
                G(cte, p)


for K in (1, 5):
    out[f"cell_emit_70perts_K{K}_ms"] = timed(lambda: emit(K))

sys.path.insert(0, f"{S}/repos/WKD")
from mdistiller.models import cifar_model_dict  # noqa: E402
x = torch.rand(100, 3, 32, 32, device=dev)
for arch, Ks in (("resnet8x4", (1, 6)), ("resnet32x4", (1,))):
    nets = [cifar_model_dict[arch][0](num_classes=100).to(dev).eval() for _ in range(max(Ks))]
    out[f"{arch}_params_M"] = sum(p.numel() for p in nets[0].parameters()) / 1e6
    for K in Ks:
        def run():
            with torch.no_grad():
                for _ in range(100):                     # 100 batches x 100 = the 10,000 test images
                    for n in nets[:K]:
                        n(x)
        out[f"{arch}_test10k_K{K}_ms"] = timed(run, reps=3)
print(json.dumps(out, indent=1))
RES = os.environ.get("SCD_REB_RESULTS") or os.path.join(os.environ.get("SCD_RUNS", "runs"), "rebuttal_results")
os.makedirs(RES, exist_ok=True)
json.dump(out, open(f"{RES}/cost_inference.json", "w"), indent=1)
