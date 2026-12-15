"""Locate the in-tree OFFICIAL mdistiller checkout and this repo's root, and put both on `sys.path`.

`repos/` is git-ignored (upstream clones are not ours; provenance lives in REFERENCES.md), so mdistiller is
never installed as a package -- it is imported in place. Every entry point in `image_kd/` calls
`ensure_paths()` before importing `mdistiller.*` or `set_distill.*`.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MDISTILLER_ROOT = REPO_ROOT / "repos" / "mdistiller"


def ensure_paths() -> None:
    """Prepend the scdistill repo root and the in-tree mdistiller checkout to `sys.path` (idempotent)."""
    if not MDISTILLER_ROOT.is_dir():
        raise FileNotFoundError(
            f"official mdistiller checkout not found at {MDISTILLER_ROOT}; "
            "clone github.com/megvii-research/mdistiller there"
        )
    for p in (str(MDISTILLER_ROOT), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
