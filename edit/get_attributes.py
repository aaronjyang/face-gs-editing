import os
import cv2
import json
import numpy as np
import mediapipe as mp
from deepface import DeepFace

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

def get_head_pose(image_cv2):
    """Calculates Yaw and Pitch using MediaPipe 3D landmarks and OpenCV."""
    img_h, img_w, img_c = image_cv2.shape
    face_3d = []
    face_2d = []

    results = face_mesh.process(cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB))
    
    if not results.multi_face_landmarks:
        return 0.0, 0.0 # Default to straight ahead if no face found

    for face_landmarks in results.multi_face_landmarks:
        for idx, lm in enumerate(face_landmarks.landmark):
            # Grab specific points: Nose, Chin, Left Eye, Right Eye, Left Mouth, Right Mouth
            if idx in [1, 152, 33, 263, 61, 291]:
                if idx == 1:
                    nose_2d = (lm.x * img_w, lm.y * img_h)
                    nose_3d = (lm.x * img_w, lm.y * img_h, lm.z * 3000)

                x, y = int(lm.x * img_w), int(lm.y * img_h)
                face_2d.append([x, y])
                face_3d.append([x, y, lm.z])       
        
        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)

        # Standard camera matrix
        focal_length = 1 * img_w
        cam_matrix = np.array([ [focal_length, 0, img_h / 2],
                                [0, focal_length, img_w / 2],
                                [0, 0, 1]])
        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        # Solve Perspective-n-Point to get rotation vector
        success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
        rmat, jac = cv2.Rodrigues(rot_vec)
        angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

        # Convert angles to degrees
        pitch = angles[0] * 360
        yaw = angles[1] * 360
        
        return round(pitch, 2), round(yaw, 2)

def process_dataset(image_dir, output_dir):
    """Processes a folder of images and generates FFHQ-UV compatible JSONs."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all images (png, jpg, jpeg)
    valid_exts = ('.png', '.jpg', '.jpeg')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_exts)]
    
    print(f"Found {len(image_files)} images. Starting processing...")
    
    for img_name in image_files:
        img_path = os.path.join(image_dir, img_name)
        base_name = os.path.splitext(img_name)[0]
        json_path = os.path.join(output_dir, f"{base_name}.json")
        
        try:
            # 1. Load Image
            img = cv2.imread(img_path)
            
            # 2. Get Head Pose (MediaPipe)
            pitch, yaw = get_head_pose(img)
            
            # 3. Get Attributes (DeepFace)
            # enforce_detection=False prevents crashes if the face is heavily stylized/synthetic
            objs = DeepFace.analyze(img_path, actions=['age', 'gender', 'emotion'], enforce_detection=False)
            df_result = objs[0] # Take the first face found
            
            # 4. Map DeepFace data to FFHQ-UV Format
            # FFHQ-UV treats "Expression" as a smile probability (0.0 to 1.0)
            expression_score = df_result['emotion']['happy'] / 100.0
            
            # FFHQ-UV uses 0 and 1 for gender
            gender_val = 1 if df_result['dominant_gender'] == 'Man' else 0
            
            # 5. Construct the Dictionary
            # Note: Baldness, Beard, and Glasses are hardcoded to defaults here. 
            # You can add separate classifiers for these later if your synthetic dataset demands it, 
            # but StyleFlow primarily relies on Age, Expression, Pitch, and Yaw.
            attributes = {
                "Age": float(df_result['age']),
                "Baldness": 0.0,
                "Beard": 0.0,
                "Expression": round(expression_score, 2),
                "Gender": gender_val,
                "Glasses": 0,
                "Pitch": pitch,
                "Yaw": yaw
            }
            
            # 6. Save JSON
            with open(json_path, 'w') as f:
                json.dump(attributes, f, indent=4)
                
            print(f"✅ Generated: {json_path}")
            
        except Exception as e:
            print(f"❌ Failed to process {img_name}: {e}")

if __name__ == "__main__":
    # --- CHANGE THESE PATHS TO MATCH YOUR DATASET ---
    IMAGE_DIR = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/FFHQ-UV/examples/dataset_examples/images"
    OUTPUT_DIR = "/scratch/gpfs/JORDANAT/ay2707/uv-finetune/FFHQ-UV/examples/dataset_examples/attributes"
    
    process_dataset(IMAGE_DIR, OUTPUT_DIR)