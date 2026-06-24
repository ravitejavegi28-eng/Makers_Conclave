"""
Model Info Script - No video needed!
Loads each YOLO model and prints what classes it detects.
"""
from ultralytics import YOLO
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

model_files = [
    "swim_drown_combined_all_v1_b12_best.pt",
    "swim_drown_multi_person_clean_v1_best.pt",
    "swim_drown_prev_best.pt",
]

print("=" * 60)
print("   SWIMMING/DROWNING MODEL INFORMATION REPORT")
print("=" * 60)

for model_file in model_files:
    model_path = os.path.join(MODELS_DIR, model_file)
    
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found: {model_file}")
        continue
    
    print(f"\n{'─' * 60}")
    print(f"📦 Model: {model_file}")
    print(f"   Size:  {os.path.getsize(model_path) / (1024*1024):.2f} MB")
    print(f"{'─' * 60}")
    
    try:
        model = YOLO(model_path)
        
        # Print classes the model detects
        print(f"   Architecture: {model.task} (YOLO)")
        print(f"   Number of Classes: {len(model.names)}")
        print(f"   Classes Detected:")
        for class_id, class_name in model.names.items():
            print(f"      Class {class_id}: {class_name}")
        
        # Print model parameters count
        total_params = sum(p.numel() for p in model.model.parameters())
        print(f"   Total Parameters: {total_params:,}")
        print(f"   Status: ✅ Model loaded successfully!")
        
    except Exception as e:
        print(f"   ❌ Error loading model: {e}")

print(f"\n{'=' * 60}")
print("   SUMMARY")
print("=" * 60)
print("These YOLO models are trained to detect swimming and")
print("drowning behavior in real-time video feeds.")
print("To test accuracy, run: python run_detection.py")
print("(with a video file or webcam)")
print("=" * 60)
