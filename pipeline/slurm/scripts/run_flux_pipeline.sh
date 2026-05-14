#!/bin/bash
#SBATCH --job-name=flux_pipeline
#SBATCH --output=/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/slurm/logs/flux_pipeline_%j.out
#SBATCH --error=/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/slurm/errs/flux_pipeline_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8       # Adjust based on your cluster's CPU limits
#SBATCH --mem=64G               # 64GB RAM should be plenty for loading the model and images
#SBATCH --gres=gpu:1            # Request 1 GPU (Flux Dev requires significant VRAM, e.g., A100 or H100)
#SBATCH --time=01:00:00         # 4 hours (adjust based on the size of your dataset)

# --- Environment Setup ---
# Uncomment and modify these lines based on how you load your Python environment on the cluster.
# For example, using Conda:
# Load environment
module load anaconda3/2024.2
conda activate flux-env

# Keep cache on scratch
export HF_HOME=/scratch/gpfs/JORDANAT/ay2707/.cache/huggingface

echo "Job started on $(hostname) at $(date)"

# # --- Step 1: Generate Canny Edges ---
# echo "========================================="
# echo "Starting Canny Edge Detection..."
# python /scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/code/generate_cannys.py

# # Optional: Add a simple check to ensure step 1 succeeded before running step 2
# if [ $? -ne 0 ]; then
#     echo "Error: Canny edge generation failed. Exiting."
#     exit 1
# fi

# --- Step 2: Run FLUX Image Edits ---
echo "========================================="
echo "Starting FLUX Image Editing..."
python /scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/code/flux_edit.py

if [ $? -ne 0 ]; then
    echo "Error: FLUX editing failed. Exiting."
    exit 1
fi

echo "========================================="
echo "Job completed successfully at $(date)"