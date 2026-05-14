import os
import pickle
import numpy as np
import torch
from PIL import Image
import tensorflow as tf
import dnnlib
import dnnlib.tflib as tflib

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
BASE_DIR = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/FFHQ-UV"
NETWORK_PKL = os.path.join(BASE_DIR, "checkpoints/stylegan_model/stylegan2-ffhq-config-f.pkl")

# Input/Output Directories
LATENT_DIR = os.path.join(BASE_DIR, "examples/dataset_examples/latents")
OUTPUT_DIR = os.path.join(BASE_DIR, "examples/dataset_examples/edit")

# Target Edit Vectors (Shape must be [1, 512] or [1, 18, 512])
EDIT_VECTOR_PATH = "mustache_direction.pt" 
YAW_VECTOR_PATH = "yaw_direction.pt" 

# ==========================================
# 2. CORE FUNCTIONS
# ==========================================
def load_stylegan():
    """Initializes TensorFlow 1.15 and loads the StyleGAN2 generator."""
    print("Loading StyleGAN2 generator...")
    tflib.init_tf()
    with open(NETWORK_PKL, 'rb') as f:
        _G, _D, Gs = pickle.load(f)
    return Gs

def render_image(Gs, dlatent):
    """Passes a W+ latent through the generator to create a 1024x1024 image."""
    # Gs.components.synthesis expects shape [batch, 18, 512]
    fmt = dict(func=tflib.convert_images_to_uint8, nchw_to_nhwc=True)
    images = Gs.components.synthesis.run(dlatent, randomize_noise=False, output_transform=fmt)
    return Image.fromarray(images[0])

# ==========================================
# 3. MAIN EXECUTION LOOP
# ==========================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    Gs = load_stylegan()
    
    # 1. Load the edit vectors
    # (If you don't have these files yet, you can replace them with np.zeros((1, 18, 512)) for testing)
    try:
        edit_vector = torch.load(EDIT_VECTOR_PATH).cpu().numpy()
        yaw_vector = torch.load(YAW_VECTOR_PATH).cpu().numpy()
    except FileNotFoundError:
        print("⚠️ Warning: Directional vectors not found. Using zero-vectors for testing.")
        edit_vector = np.zeros((1, 18, 512))
        yaw_vector = np.zeros((1, 18, 512))
    
    # 2. Set Multipliers (Tune these to change edit strength)
    edit_intensity = 2.0  # Higher = thicker mustache
    yaw_intensity = 3.0   # Higher = steeper head rotation
    
    latent_files = [f for f in os.listdir(LATENT_DIR) if f.endswith('.pt')]
    print(f"Found {len(latent_files)} latents to process.")
    
    for latent_file in latent_files:
        file_id = os.path.splitext(latent_file)[0] # e.g., '01223'
        
        # Create the spoofed folder structure: edit/01223/
        save_dir = os.path.join(OUTPUT_DIR, file_id)
        os.makedirs(save_dir, exist_ok=True)
        
        # 3. Load original E4E latent
        latent_path = os.path.join(LATENT_DIR, latent_file)
        base_latent = torch.load(latent_path).cpu().numpy()
        
        # Ensure shape is [1, 18, 512] for the generator
        if base_latent.ndim == 2:
            base_latent = np.expand_dims(base_latent, axis=0)
            
        print(f"Applying edits to {file_id}...")
        
        # 4. Math: Apply Target Edit
        edited_latent = base_latent + (edit_vector * edit_intensity)
        
        # 5. Math: Generate Yaw Variations from the Edited Latent
        latent_front = edited_latent
        latent_left = edited_latent - (yaw_vector * yaw_intensity)
        latent_right = edited_latent + (yaw_vector * yaw_intensity)
        
        # 6. Render and Save
        img_front = render_image(Gs, latent_front)
        img_front.save(os.path.join(save_dir, f"{file_id}_front.png"))
        
        img_left = render_image(Gs, latent_left)
        img_left.save(os.path.join(save_dir, f"{file_id}_left.png"))
        
        img_right = render_image(Gs, latent_right)
        img_right.save(os.path.join(save_dir, f"{file_id}_right.png"))
        
        print(f"✅ Saved Front, Left, and Right views to {save_dir}/")

if __name__ == "__main__":
    main()