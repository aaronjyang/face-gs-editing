import cv2
import numpy as np

input_path = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/original_images/00930.png"       # Your original StyleGAN render
output_path = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/edit/canny/00930_canny.png"

# 1. Load the image using OpenCV
image = cv2.imread(input_path)

# 2. Run the Canny Edge Detector
# The two numbers (100, 200) are the lower and upper thresholds.
# - If the edge map has too much noise/clutter, raise them (e.g., 150, 250).
# - If it's missing the lip lines or eyes, lower them (e.g., 50, 100).
edges = cv2.Canny(image, 60, 100)

# 3. Save the black-and-white edge map
cv2.imwrite(output_path, edges)

print(f"✅ Canny edges saved to {output_path}")