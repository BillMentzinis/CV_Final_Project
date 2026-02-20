"""
YOLOv8n Training Script for RGBT-Tiny Dataset

Train YOLOv8 nano model on RGB or IR images from RGBT-Tiny dataset.
Supports both training from scratch and fine-tuning from pretrained weights.
"""

import torch
from pathlib import Path
from ultralytics import YOLO


# =============================================================================
# CONFIGURATION
# =============================================================================

# Dataset paths
BASE_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets")
YOLO_DATASET_DIR = BASE_DIR / "RGBT-Tiny_YOLO_rgb_ir"

# Choose which modality to train on: "rgb" or "ir"
MODALITY = "rgb"

# Dataset config file
DATA_YAML = YOLO_DATASET_DIR / f"{MODALITY}_dataset.yaml"

# Output directory for training runs
OUTPUT_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\runs")

# Training settings
TRAINING_CONFIG = {
    "epochs": 250,
    "imgsz": 640,
    "batch": 16,              # RTX 4060 8GB - keep at 16
    "workers": 2,             # Reduce workers to avoid memory issues
    "device": 0,              # GPU device (0 for first GPU, "cpu" for CPU)
    "patience": 50,           # Early stopping patience (epochs without improvement)
    "optimizer": "SGD",       # "SGD", "Adam", "AdamW"
    "lr0": 0.001,              # Initial learning rate
    "lrf": 0.01,              # Final learning rate (lr0 * lrf)
    "momentum": 0.937,        # SGD momentum
    "weight_decay": 0.0005,   # Optimizer weight decay
    "warmup_epochs": 5,       # Warmup epochs
    "warmup_momentum": 0.8,   # Warmup initial momentum
    "warmup_bias_lr": 0.1,    # Warmup initial bias lr
    "close_mosaic": 10,       # Disable mosaic augmentation for final epochs
    "amp": True,              # Automatic Mixed Precision training
    "cache": False,           # Cache images in RAM (True) or disk ("disk")
    "exist_ok": True,         # Overwrite existing experiment
    "verbose": True,          # Verbose output
}


def check_gpu():
    """Check GPU availability and print info."""
    print("=" * 60)
    print("GPU Information")
    print("=" * 60)

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"CUDA available: Yes")
        print(f"GPU count: {gpu_count}")
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"  GPU {i}: {gpu_name} ({gpu_mem:.1f} GB)")
        print(f"Current device: {torch.cuda.current_device()}")
    else:
        print("CUDA available: No (will use CPU)")
    print()


def train_from_scratch(run_name=None):
    """
    Train YOLOv8n from scratch (random weights).
    Use this when you want to train without any pretrained knowledge.
    """
    if run_name is None:
        run_name = f"yolov8n_{MODALITY}_scratch"

    print("=" * 60)
    print(f"Training YOLOv8n from SCRATCH on {MODALITY.upper()} images")
    print("=" * 60)
    print(f"Dataset config: {DATA_YAML}")
    print(f"Run name: {run_name}")
    print()

    # Initialize model from YAML (random weights)
    model = YOLO("yolov8n.yaml")

    # Train
    results = model.train(
        data=str(DATA_YAML),
        project=str(OUTPUT_DIR),
        name=run_name,
        pretrained=False,
        **TRAINING_CONFIG
    )

    return results


def train_pretrained(run_name=None):
    """
    Fine-tune YOLOv8n from pretrained COCO weights.
    This is usually faster and achieves better results.
    """
    if run_name is None:
        run_name = f"yolov8n_{MODALITY}_pretrained"

    print("=" * 60)
    print(f"Fine-tuning YOLOv8n (pretrained) on {MODALITY.upper()} images")
    print("=" * 60)
    print(f"Dataset config: {DATA_YAML}")
    print(f"Run name: {run_name}")
    print()

    # Load pretrained model (downloads automatically if not present)
    model = YOLO("yolov8n.pt")

    # Train (fine-tune)
    results = model.train(
        data=str(DATA_YAML),
        project=str(OUTPUT_DIR),
        name=run_name,
        **TRAINING_CONFIG
    )

    return results


def resume_training(weights_path):
    """Resume training from a checkpoint."""
    print("=" * 60)
    print("Resuming training from checkpoint")
    print("=" * 60)
    print(f"Checkpoint: {weights_path}")
    print()

    model = YOLO(weights_path)
    results = model.train(resume=True)

    return results


def validate_model(weights_path):
    """Run validation on a trained model."""
    print("=" * 60)
    print("Running validation")
    print("=" * 60)

    model = YOLO(weights_path)
    metrics = model.val(data=str(DATA_YAML))

    print(f"\nValidation Results:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")

    return metrics


def run_inference(weights_path, source, conf=0.25, save=True):
    """Run inference on images/video."""
    print("=" * 60)
    print("Running inference")
    print("=" * 60)

    model = YOLO(weights_path)
    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        project=str(OUTPUT_DIR),
        name="predict"
    )

    return results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Check GPU
    check_gpu()

    # Verify dataset exists
    if not DATA_YAML.exists():
        print(f"ERROR: Dataset config not found: {DATA_YAML}")
        print("Please run coco_to_yolo.py first to create the dataset.")
        exit(1)

    # Choose training mode:
    # Option 1: Train from scratch (slower, needs more epochs)
    # results = train_from_scratch("yolov8n_ir_scratch")

    # Option 2: Fine-tune from pretrained weights (recommended)
    # results = train_pretrained()

    # After training, you can:
    # - Resume training: resume_training("runs/yolov8n_rgb_pretrained/weights/last.pt")
    # resume_training("runs/yolov8n_ir_scratch/weights/last.pt")
    # - Validate: validate_model("runs/yolov8n_rgb_pretrained/weights/best.pt")
    validate_model("runs/yolov8n_rgb_scratch_v2/weights/best.pt")
    # - Inference: run_inference("runs/yolov8n_rgb_pretrained/weights/best.pt", "path/to/image.jpg")

    # print("\n" + "=" * 60)
    # print("Training complete!")
    # print("=" * 60)
    # print(f"\nBest weights saved to: {OUTPUT_DIR}/yolov8n_{MODALITY}_pretrained/weights/best.pt")
    # print(f"Last weights saved to: {OUTPUT_DIR}/yolov8n_{MODALITY}_pretrained/weights/last.pt")
