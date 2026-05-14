import os
import json
import torch
from diffusers import FluxControlNetImg2ImgPipeline, FluxControlNetModel
from diffusers.utils import load_image

# --- 1. Define Paths ---
base_model = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_weights"
control_model = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/flux_controlnet/FLUX.1-dev-Controlnet-Canny"

orig_dir = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/photos/originals"
canny_dir = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/photos/canny"
json_dir = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/edit_params"
output_dir = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/photos/flux_edits"

os.makedirs(output_dir, exist_ok=True)

# --- 2. Load Models ---
print("Loading ControlNet adapter...")
controlnet = FluxControlNetModel.from_pretrained(
    control_model, 
    torch_dtype=torch.bfloat16
)

print("Loading base FLUX Img2Img pipeline...")
pipe = FluxControlNetImg2ImgPipeline.from_pretrained(
    base_model, 
    controlnet=controlnet, 
    torch_dtype=torch.bfloat16
).to("cuda")

# --- 3. Load all JSON configurations ---
print("\nLoading JSON configurations...")
edit_configs = []
for j_name in os.listdir(json_dir):
    if j_name.endswith('.json'):
        with open(os.path.join(json_dir, j_name), 'r') as f:
            edit_configs.append(json.load(f))
print(f"Loaded {len(edit_configs)} configuration files.")

# --- 4. Process Images ---
valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
total_images_processed = 0

print("\nStarting batch generation...")
for filename in os.listdir(orig_dir):
    if not filename.lower().endswith(valid_extensions):
        continue
        
    orig_path = os.path.join(orig_dir, filename)
    canny_path = os.path.join(canny_dir, filename)
    
    if not os.path.exists(canny_path):
        print(f"⚠️ Skipping {filename}: No corresponding Canny edge found.")
        continue
        
    init_image = load_image(orig_path)
    condition_image = load_image(canny_path)
    base_name = os.path.splitext(filename)[0]
    
    for config in edit_configs:
        edit_group_name = config.get("edit_name", "unnamed_edit")
        
        # Parameter Extraction
        strength = config.get("strength", 0.75)
        control_scale = config.get("control_scale", 0.6)
        # Added the guidance end parameter
        control_end = config.get("control_guidance_end", 0.4) 
        guidance = config.get("guidance_scale", 3.5)
        steps = config.get("num_inference_steps", 40)
        num_images = config.get("num_images_per_prompt", 1)
        
        generator = None
        if "seed" in config:
            generator = torch.Generator(device="cpu").manual_seed(config["seed"])
        
        for prompt_key, prompt_text in config.get("prompts", {}).items():
            for img_idx in range(num_images):
                out_name = f"{base_name}_{edit_group_name}_{prompt_key}_{img_idx}.png" if num_images > 1 else f"{base_name}_{edit_group_name}_{prompt_key}.png"
                out_path = os.path.join(output_dir, out_name)
                
                if os.path.exists(out_path):
                    continue

                print(f"  🖌️ {out_name} | Strength: {strength} | Control Scale: {control_scale} | End Step: {control_end}")
                
                # Run the pipeline with control_guidance_end
                image = pipe(
                    prompt=prompt_text,
                    image=init_image, 
                    control_image=condition_image, 
                    strength=strength, 
                    controlnet_conditioning_scale=control_scale, 
                    control_guidance_end=control_end, 
                    guidance_scale=guidance,
                    num_inference_steps=steps,
                    generator=generator
                ).images[0]
                
                image.save(out_path)
                total_images_processed += 1

print(f"\n✅ Processing complete. Total images: {total_images_processed}")