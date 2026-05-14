import torch
from diffusers import FluxControlNetImg2ImgPipeline, FluxControlNetModel
from diffusers.utils import load_image
import os

# Slurm-safe way to get your NetID
USER = os.environ.get("USER")

# Paths on your scratch disk
base_model = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_weights"
control_model = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_controlnet/FLUX.1-dev-Controlnet-Canny"

print("Loading ControlNet adapter...")
controlnet = FluxControlNetModel.from_pretrained(control_model, torch_dtype=torch.bfloat16)

print("Loading base FLUX Img2Img pipeline...")
pipe = FluxControlNetImg2ImgPipeline.from_pretrained(
    base_model, 
    controlnet=controlnet, 
    torch_dtype=torch.bfloat16
).to("cuda")

# 1. Load the images
print("Loading original and condition images...")
init_image = load_image("/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/original_images/00930.png") 
condition_image = load_image("/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/canny/00930_canny.png") 

# --- NEW: Define the Static Parameters ---
# Lock in the "sweet spot" variables for structural facial hair additions
STRENGTH = 0.8
CONTROL_SCALE = 0.4
GUIDANCE = 3.5
STEPS = 35

# --- UPDATED: The Facial Hair Prompt Dictionary ---
# Testing a gradient of density from light stubble to heavy volume.
prompts_dict = {
    "stubble": "Add heavy 5 o'clock shadow stubble to the jawline, chin, and upper lip. RAW, unedited macro photograph, keeping the original lighting, pores, and core facial structure perfectly intact.",
    "pencil_mustache": "Add a thin, elegant pencil mustache just above the upper lip. RAW, unedited macro photograph, keeping the original lighting, pores, and core facial structure perfectly intact.",
    "chevron_mustache": "Add a thick mustache with natural hair color. RAW, unedited macro photograph, keeping the original lighting, pores, and core facial structure perfectly intact.",
    "goatee": "Add a neatly trimmed dark goatee around the mouth and chin. RAW, unedited macro photograph, keeping the original lighting, pores, and core facial structure perfectly intact.",
    "full_beard": "Add a thick, full, bushy beard covering the lower face and jaw. RAW, unedited macro photograph, keeping the original lighting, pores, and core facial structure perfectly intact."
}

total_runs = len(prompts_dict)
print(f"Starting facial hair sweep: Generating {total_runs} images...")

# --- The Generation Loop ---
for i, (edit_name, prompt_text) in enumerate(prompts_dict.items()):
    print(f"\n[{i+1}/{total_runs}] Running Edit: {edit_name}")
    print(f"Prompt: {prompt_text}")
    
    # Run the pipeline with the static parameters and dynamic prompt
    image = pipe(
        prompt=prompt_text,
        image=init_image, 
        control_image=condition_image, 
        strength=STRENGTH, 
        controlnet_conditioning_scale=CONTROL_SCALE, 
        guidance_scale=GUIDANCE,
        num_inference_steps=STEPS,
    ).images[0]

    # Create a dynamic filename based on the dictionary key
    # Format: 00930_stubble.png, 00930_goatee.png, etc.
    filename = f"00930_{edit_name}.png"
    output_path = os.path.join("/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/edited_images/facial_hair_sweep", filename)
    
    # Ensure the directory exists before saving!
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    image.save(output_path)
    print(f"✅ Saved to: {filename}")

print("\n🎉 Facial hair sweep complete!")