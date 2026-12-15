"""Fetch Arc's ST-HVG-Tahoe FEWSHOT teacher (the 108.7M-param STATE teacher) + the official split TOML.

The HF repo is 514 GB, but ~500 GB of that is eval-cache h5ad (PROGRESS_LOG.md:324). We need only:
  fewshot/generalization.toml                                    (148 KB) - Arc's official fewshot split
  fewshot/state_generalization_X_hvg/checkpoints/best.ckpt       (1.07 GB) - the teacher weights
  fewshot/state_generalization_X_hvg/{config.yaml,var_dims.pkl,  (~7 MB)  - the --model-dir payload
      *_onehot_map.{pkl,pt},data_module.torch,version_0/...}                 state tx infer needs

License: Adduri, A. et al. (2025), "Predicting cellular responses to perturbation across diverse
contexts with State" - must be cited (repos/state/MODEL_LICENSE.md).
"""
import os, shutil, sys, time
from huggingface_hub import snapshot_download

SSD = os.environ.get("SCD_DATA", "data")
STAGE = os.environ.get("SCD_WORK", "work") + "/staging/st_hvg_tahoe"
DEST = os.path.join(SSD, "arc_state_se/st_hvg_tahoe")

ALLOW = [
    "fewshot/generalization.toml",
    "fewshot/state_generalization_X_hvg/checkpoints/best.ckpt",
    "fewshot/state_generalization_X_hvg/*.yaml",
    "fewshot/state_generalization_X_hvg/*.pkl",
    "fewshot/state_generalization_X_hvg/*.pt",
    "fewshot/state_generalization_X_hvg/*.torch",
    "fewshot/state_generalization_X_hvg/*.txt",
    "fewshot/state_generalization_X_hvg/version_0/*",
]

t0 = time.time()
print("[dl] arcinstitute/ST-HVG-Tahoe :: fewshot teacher + split -> staging", flush=True)
snapshot_download(
    repo_id="arcinstitute/ST-HVG-Tahoe",
    allow_patterns=ALLOW,
    local_dir=STAGE,
)
print(f"[dl] snapshot done in {(time.time()-t0)/60:.1f} min", flush=True)

# move real files into the clean data root, leaving HF metadata behind in staging
n = 0
for root, _dirs, files in os.walk(os.path.join(STAGE, "fewshot")):
    if "/.cache" in root:
        continue
    for fn in files:
        src = os.path.join(root, fn)
        rel = os.path.relpath(src, STAGE)
        dst = os.path.join(DEST, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)
        shutil.move(src, dst)
        print(f"  {os.path.getsize(dst)/1e6:>9.2f} MB  {rel}")
        n += 1
print(f"[dl] placed {n} files under {DEST}", flush=True)
print("[dl] TEACHER_DONE", flush=True)
