import torch
from diffusers import FluxImg2ImgPipeline
from diffusers.utils import load_image
import os
import getpass

# Set paths
USER = getpass.getuser()
weights_path = f"/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_weights"
input_image_path = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/original_images/og_face.png" # The image you want to edit

# 1. Load the Img2Img Pipeline
pipe = FluxImg2ImgPipeline.from_pretrained(
    weights_path, 
    torch_dtype=torch.bfloat16
).to("cuda")

# 2. Load and Prepare the Input Image
# You can use a local path or a URL
init_image = load_image(input_image_path).convert("RGB")

# 3. Define the Edit
# Prompt: What you want to add/change
# Strength: 0.0 means no change, 1.0 means ignore the original image entirely.
# For facial edits like a mustache, try 0.45 - 0.6.

prompt = "A RAW, unedited photograph of a person's face. They have a highly detailed, natural chevron mustache. Individual facial hairs, realistic skin texture, pores, 85mm lens, f/1.8, soft studio lighting, photorealistic, ultra-detailed."

image = pipe(
    prompt=prompt,
    image=init_image, 
    # OR control_image=condition_image (if using ControlNet)
    strength=0.65,          # Enough to add hair, low enough to keep texture
    guidance_scale=2.8,     # Lowers the "cartoon" saturation
    num_inference_steps=35, # 30-40 is plenty for photorealism in FLUX
).images[0]

image.save("/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/edited_images/flux_edited_face.png")