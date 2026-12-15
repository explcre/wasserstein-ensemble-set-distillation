#!/bin/bash
# tx1 = the TRAINING env (m7_fewshot_distill.py and all distillation arms).
# ONBOARDING §2.2 pins torch==2.7.0+cu126. DEVIATION: this box is 8x B200 = sm_100 (Blackwell), and the
# cu126 wheels ship NO sm_100 kernels -> every kernel launch would fail. Same torch VERSION (2.7.0), cu128
# build, which is the earliest CUDA build with sm_100 support. Nothing else changed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
export PIP_CACHE_DIR=$SCD_WORK/pip_cache
ENV=$SCD_ENVS/tx1

rm -rf "$ENV"
python3.10 -m venv "$ENV"
"$ENV/bin/pip" -q install -U pip wheel setuptools

echo "### torch 2.7.0+cu128 (Blackwell/sm_100) ###"
"$ENV/bin/pip" install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -3

echo "### scientific stack + geomloss (REQUIRED for the Sinkhorn beyond-Wasserstein arm) ###"
"$ENV/bin/pip" install anndata scanpy numpy scipy pandas wandb geomloss tomli h5py 2>&1 | tail -3

# ---- DEPS THE ONBOARDING DOC OMITS. Both were added by hand during the first bringup and were MISSING from this
# ---- script, so the post-preemption rebuild on 2026-07-29 produced a broken env (`import m7_fewshot_distill`
# ---- died on `import ot`). Fixed here so a future recovery is self-sufficient.
#  pot  : POT / Python Optimal Transport, pulled in via m5 -> m2d -> m2b_residual_generator (`import ot`).
#  arc-state: NOT inference-only as ONBOARDING §2.2 claims -- the STUDENT needs it. StateSetStudent ->
#             build_small_state -> `from state.tx.models.state_transition import StateTransitionPerturbationModel`.
#             Verified safe: it does NOT disturb torch 2.7.0+cu128 (checked after install).
echo "### pot + arc-state (see comment: ONBOARDING omits both; the student imports arc-state) ###"
"$ENV/bin/pip" install pot arc-state 2>&1 | tail -3

echo "### verify ###"
"$ENV/bin/python" - <<'EOF'
import torch, anndata, scanpy, geomloss, numpy, scipy, pandas, h5py, tomli
print("torch      ", torch.__version__, "cuda", torch.version.cuda)
print("cuda avail ", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
print("arch list  ", torch.cuda.get_arch_list())
if torch.cuda.is_available():
    print("dev0       ", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    x = torch.randn(4096, 4096, device="cuda"); y = (x @ x.T).sum().item()
    print("sm_100 matmul OK ->", f"{y:.1f}")
print("anndata", anndata.__version__, "| scanpy", scanpy.__version__, "| numpy", numpy.__version__)
print("geomloss OK, tomli OK, h5py", h5py.__version__)
EOF
echo "TX1_BUILD_DONE"
