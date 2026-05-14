import torch
from diffusers import FluxControlNetImg2ImgPipeline, FluxControlNetModel
from diffusers.utils import load_image
import os
import itertools 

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

# --- UPDATED: The "Surface Overwrite" Prompt ---
prompt = "Apply heavy, vibrant clown makeup to this person's face. Stark white greasepaint base, a painted red nose, and an exaggerated painted red smile extending onto the cheeks. RAW, unedited macro photograph, keeping the original lighting, pores, and core facial structure perfectly intact. f/1.8, cinematic."

# --- UPDATED: The Parameter Grid for Makeup ---
# Shifted to higher strength, lower control, and higher guidance
# 3 strengths * 3 control scales * 2 guidance scales = 18 total images
strengths = [0.75, 0.80, 0.85] 
control_scales = [0.30, 0.35, 0.40]
guidance_scales = [4.0, 4.5]

# Generate all possible combinations
parameter_combinations = list(itertools.product(strengths, control_scales, guidance_scales))
total_runs = len(parameter_combinations)

print(f"Starting parameter sweep: Generating {total_runs} images...")

# --- The Generation Loop ---
for i, (strength, control_scale, guidance) in enumerate(parameter_combinations):
    print(f"\n[{i+1}/{total_runs}] Running with Strength: {strength} | Control: {control_scale} | Guidance: {guidance}")
    
    # Run the pipeline with the current parameter set
    image = pipe(
        prompt=prompt,
        image=init_image, 
        control_image=condition_image, 
        strength=strength, 
        controlnet_conditioning_scale=control_scale, 
        guidance_scale=guidance,
        num_inference_steps=40, # Bumped slightly for heavy texture resolution
    ).images[0]

# --- UPDATED: Dynamic filename ---
    filename = f"00930_clown_s{strength}_c{control_scale}_g{guidance}.png"
    output_path = os.path.join("/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/edited_images/clown_test", filename)
    
    # ADD THIS LINE RIGHT HERE:
    # This automatically creates the 'clown_test' folder if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
    image.save(output_path)
    print(f"✅ Saved to: {filename}")

print("\n🎉 Parameter sweep complete!")