"""Shared local model path resolution for editing backends."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def model_root() -> Path:
    """Return the local Hugging Face model root.

    Cluster defaults live outside the repo, but callers can move the project
    by setting ``FACEGS_MODEL_ROOT`` instead of editing backend code.
    """

    return Path(
        os.environ.get(
            "FACEGS_MODEL_ROOT",
            "/scratch/gpfs/JORDANAT/caleb/models/hf",
        )
    )


def scratch_root() -> Path:
    """Return the cluster scratch root used for non-HF local dependencies."""

    return Path(os.environ.get("FACEGS_SCRATCH_ROOT", "/scratch/gpfs/JORDANAT/caleb"))


def existing_model_dir(dirname: str, *, env_var: Optional[str] = None) -> Optional[str]:
    """Resolve ``dirname`` under :func:`model_root`, with optional env override."""

    if env_var:
        env = os.environ.get(env_var)
        if env and Path(env).is_dir():
            return env
    candidate = model_root() / dirname
    if candidate.is_dir():
        return str(candidate)
    return None
