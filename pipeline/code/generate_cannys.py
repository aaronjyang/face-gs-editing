import cv2
import os

# Define input and output directories
input_dir = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/photos/originals"
output_dir = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/pipeline/photos/canny"

# Create the output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Common image extensions to look for
valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')

# Counter for tracking progress
processed_count = 0

for filename in os.listdir(input_dir):
    # Check if the file is an image based on its extension
    if filename.lower().endswith(valid_extensions):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Read the image
        img = cv2.imread(input_path)
        
        if img is None:
            print(f"Warning: Could not read {filename}. Skipping.")
            continue
            
        # Convert to grayscale (best practice for Canny edge detection)
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection
        # You may need to adjust the thresholds (100 and 200) based on your specific images
        edges = cv2.Canny(gray_img, 75, 150)
        
        # Save the resulting edge image
        cv2.imwrite(output_path, edges)
        
        processed_count += 1
        print(f"Processed: {filename}")

print(f"\nDone! Successfully processed {processed_count} images.")