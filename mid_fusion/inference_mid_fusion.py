import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt

# 1. Load your fusion model (using the wrapper from your training script)
# Replace with the actual path to your Phase 2 best weights
model_path = r'C:\Users\billmentz\MAIN\Postgrad\CV\final_project\runs\mid_fusion\mlp_best_phase2\weights\best.pt'
model = YOLO(model_path) 

def run_fused_inference(rgb_path, ir_path):
    # Load and stack images exactly as the dataset does
    rgb = cv2.imread(str(rgb_path))
    ir = cv2.imread(str(ir_path))
    ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]))
    
    # Create the 6-channel input: (H, W, 6)
    fused = np.dstack([rgb, ir])
    
    # Run prediction
    # We pass the numpy array directly; YOLOv8 handles the tensor conversion
    results = model.predict(fused, imgsz=640, conf=0.25)[0]
    
    # Visualize
    annotated_img = results.plot() # Returns BGR image with boxes
    return annotated_img

# 2. Pick a test sample
test_rgb = Path(r'Your\Test\Path\rgb\image_001.jpg')
test_ir = Path(r'Your\Test\Path\ir\image_001.jpg')

fused_result = run_fused_inference(test_rgb, test_ir)

# 3. Plot for comparison
plt.figure(figsize=(12, 6))
plt.imshow(cv2.cvtColor(fused_result, cv2.COLOR_BGR2RGB))
plt.title("Mid-Fusion (RGB+IR) Detections")
plt.axis('off')
plt.show()