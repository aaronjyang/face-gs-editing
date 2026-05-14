"""Hugging Face cache and offline-policy helpers for compiler/editor assets.

Runtime entry points need to point Hugging Face-backed components such as
Qwen, identity editors, and metric models at the shared FaceGS cache without
overriding ``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE``. Della compute nodes
cannot reach huggingface.co at runtime, so cluster wrappers own those offline
flags once the local cache is populated.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

DEFAULT_HF_CACHE: str = str(
    Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "huggingface"
)

_HF_CACHE_VARS: tuple[str, ...] = ("HF_HOME", "TRANSFORMERS_CACHE", "HF_HUB_CACHE")


def ensure_hf_cache_env(extra_vars: Iterable[str] = ()) -> None:
    """Populate HF cache environment variables if they are not already set.

    Never touches ``HF_HUB_OFFLINE``/``TRANSFORMERS_OFFLINE`` because the
    cluster wrapper owns that policy.
    """
    targets = tuple(_HF_CACHE_VARS) + tuple(extra_vars)
    for var in targets:
        if var not in os.environ:
            os.environ[var] = DEFAULT_HF_CACHE


def is_hf_offline() -> bool:
    """Return True when HF-backed components must use only the local cache."""
    return (
        os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )
