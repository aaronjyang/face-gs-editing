#!/usr/bin/env python3
"""Run FLUX.1 Kontext on one image from the isolated FLUX env.

This script is deliberately tiny and dependency-light so the main faceGS
Python 3.8 environment can invoke FLUX through a subprocess without importing
new torch/diffusers packages in-process.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _dtype(name: str):
    import torch

    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(str(name).lower(), torch.bfloat16)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=os.environ.get("FACEGS_DEVICE", "cuda"))
    parser.add_argument("--dtype", default=os.environ.get("FACEGS_DTYPE", "bfloat16"))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("FACEGS_FLUX_KONTEXT_STEPS", "28")))
    parser.add_argument("--guidance", type=float, default=float(os.environ.get("FACEGS_FLUX_KONTEXT_GUIDANCE", "2.5")))
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        default=os.environ.get("FACEGS_FLUX_CPU_OFFLOAD", "0").lower()
        in {"1", "true", "yes", "on"},
    )
    parser.add_argument(
        "--vae-slicing",
        action="store_true",
        default=os.environ.get("FACEGS_FLUX_VAE_SLICING", "1").lower()
        not in {"0", "false", "no", "off"},
    )
    parser.add_argument(
        "--vae-tiling",
        action="store_true",
        default=os.environ.get("FACEGS_FLUX_VAE_TILING", "1").lower()
        not in {"0", "false", "no", "off"},
    )
    parser.add_argument("--local-files-only", action="store_true", default=True)
    args = parser.parse_args()

    import torch
    from diffusers import FluxKontextPipeline

    image = Image.open(args.input).convert("RGB")
    pipe = FluxKontextPipeline.from_pretrained(
        str(args.model_dir),
        torch_dtype=_dtype(args.dtype),
        local_files_only=bool(args.local_files_only),
    )
    if args.vae_slicing and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if args.vae_tiling and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if args.cpu_offload and str(args.device).startswith("cuda"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(args.device)
    generator_device = args.device if str(args.device).startswith("cuda") else "cpu"
    gen = torch.Generator(device=generator_device).manual_seed(int(args.seed))
    out = pipe(
        prompt=args.prompt,
        image=image,
        guidance_scale=float(args.guidance),
        num_inference_steps=int(args.steps),
        generator=gen,
    ).images[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(out.convert("RGB"), dtype=np.uint8)
    out.convert("RGB").save(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
