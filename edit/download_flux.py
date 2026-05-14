import os
from huggingface_hub import snapshot_download

# This ensures we use the scratch space
target_dir = f"/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_weights"

print(f"Starting download to {target_dir}...")

snapshot_download(
    repo_id="black-forest-labs/FLUX.1-dev",
    local_dir=target_dir,
    local_dir_use_symlinks=False, # Essential for cluster portability
    ignore_patterns=["*.msgpack", "*.ckpt"] # Only download safetensors
)

print("Download complete!")