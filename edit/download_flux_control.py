import os
from huggingface_hub import snapshot_download

# Get your NetID safely
USER = os.environ.get("USER")

# We are downloading the standard Canny edge model
repo_id = "InstantX/FLUX.1-dev-Controlnet-Canny"

# Route it safely to your scratch disk
target_dir = f"/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_controlnet/FLUX.1-dev-Controlnet-Canny"

print(f"Starting download to {target_dir}...")

snapshot_download(
    repo_id=repo_id,
    local_dir=target_dir,
    local_dir_use_symlinks=False, # Crucial for Della's file system
    ignore_patterns=["*.msgpack", "*.ckpt", "*.bin"] # We only want the modern .safetensors
)

print("✅ ControlNet Download complete!")