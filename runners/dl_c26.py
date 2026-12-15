"""Fetch the 61 GB Tahoe ground-truth holdout file (c26 = cell line C32) into the clean data root.

Downloads into a STAGING dir then moves the single .h5ad into $SSD, so the data root ends up
holding data/models only (no HF .cache metadata, no partial files).
"""
import os, shutil, sys, time
from huggingface_hub import hf_hub_download

SSD = os.environ.get("SCD_DATA", "data")
STAGE = os.environ.get("SCD_WORK", "work") + "/staging/c26"
DEST = os.path.join(SSD, "arc_data/tahoe_holdout_h5ad/c26.h5ad")

if os.path.exists(DEST):
    print(f"[dl] already present: {DEST} ({os.path.getsize(DEST)/1e9:.2f} GB)")
    sys.exit(0)

os.makedirs(STAGE, exist_ok=True)
t0 = time.time()
print("[dl] arcinstitute/State-Tahoe-Filtered :: c26.h5ad -> staging", flush=True)
p = hf_hub_download(
    repo_id="arcinstitute/State-Tahoe-Filtered",
    filename="c26.h5ad",
    repo_type="dataset",
    local_dir=STAGE,
)
sz = os.path.getsize(p)
dt = time.time() - t0
print(f"[dl] downloaded {sz/1e9:.2f} GB in {dt/60:.1f} min ({sz/1e6/max(dt,1):.0f} MB/s)", flush=True)

os.makedirs(os.path.dirname(DEST), exist_ok=True)
shutil.move(p, DEST)  # same filesystem -> instant rename
print(f"[dl] placed -> {DEST} ({os.path.getsize(DEST)/1e9:.2f} GB)", flush=True)
print("[dl] C26_DONE", flush=True)
