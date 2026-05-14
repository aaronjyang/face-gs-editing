#!/usr/bin/env python3
"""Download and verify FaceGS edit-backend and metric-model assets.

Diffusion checkpoints are fetched via ``huggingface_hub.snapshot_download``.
Optional metric weights support quantitative evaluation:

- **ArcFace / InsightFace** (``--with-arcface``): Deng et al., *ArcFace:
  Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
  The ``buffalo_l`` ONNX pack is pulled through the InsightFace Python API
  (see https://github.com/deepinsight/insightface#model-zoo ).
- **CLIP ViT-L/14** (``--with-clip``): Radford et al., *Learning
  Transferable Visual Models From Natural Language Supervision*, ICML 2021.
  We download the OpenAI-released ``ViT-L-14.pt`` checkpoint (same file
  consumed by ``pip install git+https://github.com/openai/CLIP.git``), not
  Hugging Face hub ``open_clip``, because some compute nodes block HF
  outbound access.

Other bundles:

- **InstructPix2Pix**: Brooks et al., *InstructPix2Pix: Learning to Follow
  Image Editing Instructions*, CVPR 2023 — repo ``timbrooks/instruct-pix2pix``.
- **SDXL IP2P**, **BrushEdit**, **FLUX Kontext**: see ``MODELS`` and
  ``THIRD_PARTY_NOTICES.md``.

Secrets are read only from HF_TOKEN / HUGGING_FACE_HUB_TOKEN and are never
printed or written to disk by this script.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Iterable, Optional


DEFAULT_INSTALL_ROOT = Path("/scratch/gpfs/JORDANAT/caleb/models/hf")
DEFAULT_THIRD_PARTY_ROOT = Path("/scratch/gpfs/JORDANAT/caleb/third_party")
DEFAULT_ARCFACE_ROOT = Path("/scratch/gpfs/JORDANAT/caleb/models/insightface")
DEFAULT_CLIP_CACHE = Path("/scratch/gpfs/JORDANAT/caleb/models/clip")
DEFAULT_HF_HOME = Path("/scratch/gpfs/JORDANAT/caleb/models/hf")
BRUSHEDIT_CODE_REPO = "https://github.com/TencentARC/BrushEdit.git"

ARCFACE_PACK_NAME = "buffalo_l"
CLIP_MODEL_NAME = "ViT-L/14"
# Official OpenAI CLIP ViT-L/14 weight URL (documented in openai/CLIP README).
CLIP_CHECKPOINT_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"
)
CLIP_CHECKPOINT_NAME = "ViT-L-14.pt"

MODELS = {
    "ip2p": {
        "repo_id": "timbrooks/instruct-pix2pix",
        "target": "instruct-pix2pix",
        "required": True,
    },
    "sdxl_ip2p": {
        "repo_id": "diffusers/sdxl-instructpix2pix-768",
        "target": "sdxl-instructpix2pix-768",
        "required": False,
    },
    "brushedit": {
        "repo_id": "TencentARC/BrushEdit",
        "target": "BrushEdit",
        "required": False,
    },
    "flux_kontext": {
        "repo_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "target": "FLUX.1-Kontext-dev",
        "required": False,
        "gated": True,
    },
}


def _hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _download_model(
    *,
    name: str,
    install_root: Path,
    dry_run: bool,
) -> Dict[str, object]:
    spec = MODELS[name]
    target = install_root / str(spec["target"])
    if target.is_dir() and any(target.iterdir()):
        return {
            "name": name,
            "repo_id": spec["repo_id"],
            "target": str(target),
            "status": "present",
            "required": bool(spec.get("required", False)),
        }
    if dry_run:
        return {
            "name": name,
            "repo_id": spec["repo_id"],
            "target": str(target),
            "status": "missing",
            "required": bool(spec.get("required", False)),
        }

    from huggingface_hub import snapshot_download

    token = _hf_token()
    try:
        snapshot_download(
            repo_id=str(spec["repo_id"]),
            local_dir=str(target),
            local_dir_use_symlinks=False,
            token=token,
            resume_download=True,
        )
        return {
            "name": name,
            "repo_id": spec["repo_id"],
            "target": str(target),
            "status": "downloaded",
            "required": bool(spec.get("required", False)),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": name,
            "repo_id": spec["repo_id"],
            "target": str(target),
            "status": "failed",
            "required": bool(spec.get("required", False)),
            "gated": bool(spec.get("gated", False)),
            "error": str(exc).replace(token or "", "[REDACTED]"),
        }


def _selected(names: Iterable[str]) -> Iterable[str]:
    out = list(names)
    if not out or out == ["all"]:
        return MODELS.keys()
    unknown = sorted(set(out) - set(MODELS))
    if unknown:
        raise SystemExit(f"Unknown model names: {unknown}; valid={sorted(MODELS)}")
    return out


def _download_arcface(*, arcface_root: Path, dry_run: bool) -> Dict[str, object]:
    target = arcface_root / "models" / ARCFACE_PACK_NAME
    if target.is_dir() and any(target.glob("*.onnx")):
        return {
            "name": "arcface",
            "pack": ARCFACE_PACK_NAME,
            "target": str(target),
            "status": "present",
            "required": False,
        }
    if dry_run:
        return {
            "name": "arcface",
            "pack": ARCFACE_PACK_NAME,
            "target": str(target),
            "status": "missing",
            "required": False,
        }
    arcface_root.mkdir(parents=True, exist_ok=True)
    try:
        from insightface.app import FaceAnalysis  # noqa: PLC0415

        app = FaceAnalysis(name=ARCFACE_PACK_NAME, root=str(arcface_root))
        app.prepare(ctx_id=-1, det_size=(640, 640))
        return {
            "name": "arcface",
            "pack": ARCFACE_PACK_NAME,
            "target": str(target),
            "status": "downloaded",
            "required": False,
        }
    except Exception as exc:
        return {
            "name": "arcface",
            "pack": ARCFACE_PACK_NAME,
            "target": str(target),
            "status": "failed",
            "required": False,
            "error": str(exc),
        }


def _download_clip(*, clip_cache: Path, dry_run: bool) -> Dict[str, object]:
    target = clip_cache / CLIP_CHECKPOINT_NAME
    if target.is_file() and target.stat().st_size > 100 * 1024 * 1024:
        return {
            "name": "clip",
            "model": CLIP_MODEL_NAME,
            "target": str(target),
            "status": "present",
            "required": False,
        }
    if dry_run:
        return {
            "name": "clip",
            "model": CLIP_MODEL_NAME,
            "target": str(target),
            "status": "missing",
            "required": False,
        }
    clip_cache.mkdir(parents=True, exist_ok=True)
    try:
        import urllib.request  # noqa: PLC0415

        urllib.request.urlretrieve(CLIP_CHECKPOINT_URL, str(target))
        return {
            "name": "clip",
            "model": CLIP_MODEL_NAME,
            "target": str(target),
            "status": "downloaded",
            "required": False,
        }
    except Exception as exc:
        return {
            "name": "clip",
            "model": CLIP_MODEL_NAME,
            "target": str(target),
            "status": "failed",
            "required": False,
            "error": str(exc),
        }


def _ensure_brushedit_code(*, third_party_root: Path, dry_run: bool) -> Dict[str, object]:
    target = third_party_root / "BrushEdit"
    src_dir = target / "src" / "diffusers" / "pipelines" / "brushnet"
    if src_dir.is_dir():
        return {
            "name": "brushedit_code",
            "target": str(target),
            "status": "present",
            "required": False,
        }
    if dry_run:
        return {
            "name": "brushedit_code",
            "target": str(target),
            "status": "missing",
            "required": False,
        }
    third_party_root.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", BRUSHEDIT_CODE_REPO, str(target)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return {
            "name": "brushedit_code",
            "target": str(target),
            "status": "downloaded",
            "required": False,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": "brushedit_code",
            "target": str(target),
            "status": "failed",
            "required": False,
            "error": str(exc),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install-root", type=Path, default=DEFAULT_INSTALL_ROOT)
    parser.add_argument("--models", nargs="*", default=["all"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--third-party-root", type=Path, default=DEFAULT_THIRD_PARTY_ROOT)
    parser.add_argument("--skip-brushedit-code", action="store_true")
    parser.add_argument("--with-arcface", action="store_true",
                        help="Download insightface buffalo_l for ArcFace identity metric.")
    parser.add_argument("--with-clip", action="store_true",
                        help="Download OpenAI CLIP ViT-L/14 .pt (Radford et al., ICML 2021) for CLIP metrics.")
    parser.add_argument("--arcface-root", type=Path, default=DEFAULT_ARCFACE_ROOT)
    parser.add_argument("--clip-cache", type=Path, default=DEFAULT_CLIP_CACHE)
    parser.add_argument("--skip-diffusers", action="store_true",
                        help="Skip the diffusion-model snapshot downloads (useful when only fetching metric weights).")
    args = parser.parse_args()

    args.install_root.mkdir(parents=True, exist_ok=True)
    results: list = []
    if not args.skip_diffusers:
        results.extend(
            _download_model(name=name, install_root=args.install_root, dry_run=bool(args.dry_run))
            for name in _selected(args.models)
        )

    if not args.skip_brushedit_code and not args.skip_diffusers:
        results.append(
            _ensure_brushedit_code(
                third_party_root=args.third_party_root,
                dry_run=bool(args.dry_run),
            )
        )

    if args.with_arcface:
        results.append(
            _download_arcface(arcface_root=args.arcface_root, dry_run=bool(args.dry_run))
        )
    if args.with_clip:
        results.append(
            _download_clip(clip_cache=args.clip_cache, dry_run=bool(args.dry_run))
        )

    payload = {"install_root": str(args.install_root), "results": results}
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    failed_required = [
        r for r in results if r.get("required") and r.get("status") not in {"present", "downloaded"}
    ]
    return 1 if failed_required else 0


if __name__ == "__main__":
    raise SystemExit(main())
