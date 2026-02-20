"""
Fusion Model Evaluation Script

Evaluate the 4-channel RGB+IR fusion model on the validation set.
Uses Ultralytics validation pipeline with custom 4-channel dataloader.

Usage:
    python fusion/evaluate_fusion.py --weights runs/fusion_test_5ep/weights/best.pt
    python fusion/evaluate_fusion.py --weights runs/fusion_test_5ep/weights/best.pt --conf 0.5
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime
import sys

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn

# Add parent to path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
PROJECT_ROOT = FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER
from ultralytics.cfg import get_cfg, DEFAULT_CFG
import cv2


# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_DIR = PROJECT_ROOT / "Datasets" / "RGBT-Tiny_YOLO_rgb_ir"
OUTPUT_DIR = PROJECT_ROOT / "evaluation_results"
FUSION_DIR = PROJECT_ROOT / "fusion"
DATA_YAML = FUSION_DIR / "fusion_dataset.yaml"

RGB_ROOT = DATASET_DIR / "rgb"
IR_ROOT = DATASET_DIR / "ir"

CLASS_NAMES = ["ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane"]


# =============================================================================
# CUSTOM FUSION DATASET (same as training)
# =============================================================================

class RGBTFusionYOLODataset(YOLODataset):
    """Custom YOLO dataset that loads paired RGB+IR images."""

    def __init__(self, *args, ir_root=None, **kwargs):
        self.ir_root = Path(ir_root) if ir_root else None
        super().__init__(*args, **kwargs)

    def load_image(self, i, rect_mode=True):
        """Load RGB and IR images, combine into 4-channel."""
        im = self.ims[i]
        if im is None:
            im_file = self.im_files[i]
            im, hw_orig, hw_resized = self._load_fused_image(im_file, rect_mode)
            self.ims[i] = im
            self.im_hw0[i] = hw_orig
            self.im_hw[i] = hw_resized

            if self.augment:
                self.buffer.append(i)
                if len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def _load_fused_image(self, im_file, rect_mode=True):
        """Load and fuse RGB + IR images."""
        im = cv2.imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image not found: {im_file}")

        h0, w0 = im.shape[:2]
        ir_im = self._load_ir_image(im_file, (h0, w0))

        # Ensure IR is 2D grayscale
        if ir_im.ndim == 3:
            if ir_im.shape[2] >= 3:
                ir_im = cv2.cvtColor(ir_im, cv2.COLOR_BGR2GRAY)
            else:
                ir_im = ir_im[:, :, 0]

        # Resize if needed
        r = self.imgsz / max(h0, w0)
        if r != 1:
            interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
            new_size = (int(w0 * r), int(h0 * r))
            im = cv2.resize(im, new_size, interpolation=interp)
            ir_im = cv2.resize(ir_im, new_size, interpolation=interp)

        if ir_im.shape[:2] != im.shape[:2]:
            ir_im = cv2.resize(ir_im, (im.shape[1], im.shape[0]))

        fused = np.dstack([im, ir_im])
        return fused, (h0, w0), fused.shape[:2]

    def _load_ir_image(self, rgb_path, shape):
        """Load corresponding IR image."""
        if self.ir_root is None:
            return np.zeros(shape, dtype=np.uint8)

        filename = Path(rgb_path).name
        rgb_path_str = str(rgb_path)

        if '/train/' in rgb_path_str or '\\train\\' in rgb_path_str:
            ir_path = self.ir_root / "train" / "images" / filename
        elif '/val/' in rgb_path_str or '\\val\\' in rgb_path_str:
            ir_path = self.ir_root / "val" / "images" / filename
        else:
            ir_path = self.ir_root / "images" / filename
            if not ir_path.exists():
                ir_path = self.ir_root / "train" / "images" / filename
                if not ir_path.exists():
                    ir_path = self.ir_root / "val" / "images" / filename

        ir_im = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        if ir_im is None:
            return np.zeros(shape, dtype=np.uint8)
        return ir_im


# =============================================================================
# CUSTOM FUSION VALIDATOR
# =============================================================================

class FusionDetectionValidator(DetectionValidator):
    """Validator that uses 4-channel fusion dataset."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None, ir_root=None):
        super().__init__(dataloader=dataloader, save_dir=save_dir, args=args, _callbacks=_callbacks)
        self.ir_root = ir_root

    def __call__(self, trainer=None, model=None):
        """Override to ensure 4 channels is set after data loading."""
        # Setup data BEFORE calling parent - this is where channels gets set to 3
        if self.data is None or not isinstance(self.data, dict) or 'val' not in self.data:
            from ultralytics.data.utils import check_det_dataset
            self.data = check_det_dataset(self.args.data)

        # CRITICAL: Override channels to 4 for fusion
        self.data["channels"] = 4

        # Now call parent which will use our 4-channel setting
        return super().__call__(trainer=trainer, model=model)

    def setup_model(self, model, callbacks=None):
        """Override to prevent default warmup with wrong channel count."""
        # Call parent setup
        super().setup_model(model, callbacks)

        # Force 4 channels after model setup
        if hasattr(self.model, 'warmup'):
            # Monkey-patch warmup to use 4 channels
            original_warmup = self.model.warmup
            def warmup_4ch(imgsz=(640, 640)):
                # Create 4-channel dummy input instead of 3-channel
                import torch
                device = next(self.model.model.parameters()).device
                dummy = torch.zeros(1, 4, *imgsz, device=device, dtype=torch.float32)
                self.model.model.eval()
                with torch.no_grad():
                    self.model.model(dummy)
            self.model.warmup = warmup_4ch

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build fusion validation dataset."""
        # Get stride from model if available, otherwise use default
        if hasattr(self, 'model') and self.model is not None and hasattr(self.model, 'stride'):
            gs = max(int(self.model.stride.max()), 32)
        else:
            gs = 32

        ir_root = self.ir_root
        if ir_root is None:
            img_path_str = str(img_path)
            if 'rgb' in img_path_str:
                ir_base = img_path_str.replace('/rgb/', '/ir/').replace('\\rgb\\', '\\ir\\')
                ir_root = Path(ir_base).parent.parent

        return RGBTFusionYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=False,
            hyp=self.args,
            rect=True,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.5,
            prefix="val: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            ir_root=ir_root,
        )


# =============================================================================
# LATENCY MEASUREMENT
# =============================================================================

def measure_inference_latency(model, imgsz=640, num_warmup=10, num_runs=100, device=None):
    """
    Measure inference latency with proper GPU warmup and synchronization.

    Args:
        model: YOLO model
        imgsz: Input image size
        num_warmup: Number of warmup iterations
        num_runs: Number of timed iterations
        device: Device to use

    Returns:
        Dictionary with latency statistics (in milliseconds)
    """
    if device is None:
        device = next(model.model.parameters()).device

    # Create dummy 4-channel input
    dummy_input = torch.randn(1, 4, imgsz, imgsz, device=device, dtype=torch.float32)

    model.model.eval()

    # GPU warmup
    print(f"  Warming up ({num_warmup} iterations)...")
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model.model(dummy_input)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    # Timed runs
    print(f"  Measuring latency ({num_runs} iterations)...")
    latencies = []

    with torch.no_grad():
        for _ in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            _ = model.model(dummy_input)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)  # Convert to ms

    latencies = np.array(latencies)

    return {
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "median_ms": float(np.median(latencies)),
        "fps": float(1000.0 / np.mean(latencies)),
        "num_runs": num_runs
    }


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_fusion_model(weights_path):
    """Load fusion model weights into a 4-channel architecture."""
    weights_path = Path(weights_path)
    print(f"Loading model from: {weights_path}")

    # Load the model - Ultralytics will handle the architecture
    model = YOLO(str(weights_path))

    # Set yaml ch=4 if available (for internal model checks, not validator args)
    if hasattr(model.model, 'yaml') and model.model.yaml is not None:
        model.model.yaml['ch'] = 4

    # Verify it has 4-channel input
    first_conv = model.model.model[0].conv
    if first_conv.in_channels != 4:
        print(f"WARNING: Model has {first_conv.in_channels} input channels, expected 4")
        print("This model may not be a fusion model.")

    print(f"Model loaded: {first_conv.in_channels} input channels")
    return model


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_model(weights_path, conf_threshold=0.001, iou_threshold=0.6,
                   batch_size=16, save_results=True, data_yaml=None, ir_root=None):
    """
    Evaluate fusion model using Ultralytics validation pipeline.

    Args:
        weights_path: Path to trained fusion model weights
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        batch_size: Batch size for validation
        save_results: Whether to save plots and metrics
        data_yaml: Path to dataset YAML (default: fusion_dataset.yaml)
        ir_root: Path to IR images root (default: IR_ROOT)

    Returns:
        Dictionary containing evaluation metrics
    """
    weights_path = Path(weights_path)
    data_yaml = Path(data_yaml) if data_yaml else DATA_YAML
    ir_root = Path(ir_root) if ir_root else IR_ROOT

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    print("=" * 70)
    print("FUSION MODEL EVALUATION")
    print("=" * 70)
    print(f"Weights: {weights_path}")
    print(f"Dataset: {data_yaml}")
    print(f"IR Root: {ir_root}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IoU threshold: {iou_threshold}")
    print(f"Batch size: {batch_size}")
    print()

    # Check GPU
    device = "0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")
    print()

    # Load model
    model = load_fusion_model(weights_path)

    # Set channel count on model
    model.model.ch = 4

    # Get the device object
    device_obj = torch.device(f"cuda:{device}" if device != "cpu" and torch.cuda.is_available() else "cpu")

    # Move model to device and set to eval mode
    model.model.to(device_obj)
    model.model.eval()

    # Perform manual warmup with 4-channel tensor BEFORE any Ultralytics code runs
    print("Warming up model with 4-channel input...")
    dummy_input = torch.zeros(1, 4, 640, 640, device=device_obj)
    with torch.no_grad():
        for _ in range(3):
            model.model(dummy_input)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print("Warmup complete.")

    # CRITICAL: Monkey-patch the AutoBackend's warmup method BEFORE validation
    # This prevents Ultralytics from trying to run warmup with 3-channel input
    if hasattr(model, 'predictor') and model.predictor is not None:
        if hasattr(model.predictor, 'model') and hasattr(model.predictor.model, 'warmup'):
            model.predictor.model.warmup = lambda *args, **kwargs: None

    # Also patch on the model itself if it has AutoBackend wrapper
    original_model = model.model

    # Create custom args for validation
    from ultralytics.cfg import get_cfg
    overrides = {
        'data': str(data_yaml),
        'batch': batch_size,
        'imgsz': 640,
        'conf': conf_threshold,
        'iou': iou_threshold,
        'device': device,
        'plots': True,
        'save_json': True,
        'task': 'detect',
        'mode': 'val',
    }
    args = get_cfg(overrides=overrides)

    # Create our custom validator directly
    print("Setting up validator...")
    validator = FusionDetectionValidator(args=args, ir_root=ir_root)

    # Load and set the data configuration with 4 channels
    from ultralytics.data.utils import check_det_dataset
    validator.data = check_det_dataset(str(data_yaml))
    validator.data["channels"] = 4

    # Set model on validator - this is what val() normally does
    validator.model = model.model
    validator.device = device_obj
    validator.args.half = False  # Use full precision for evaluation

    # Run validation by calling the validator directly with our model
    # We need to wrap the model in AutoBackend format that validator expects
    print("Running validation...")
    print("-" * 70)

    # The validator.__call__ expects to receive the model and will set it up
    # We need to bypass the normal setup to avoid the 3-channel warmup
    # So we'll call the validation loop more directly

    # Build the dataloader
    validator.dataloader = validator.get_dataloader(
        validator.data.get('val') or validator.data.get('test'),
        batch_size
    )

    # Create save directory
    from pathlib import Path as P
    save_dir = P(model.trainer.save_dir if hasattr(model, 'trainer') and model.trainer else
                 f"runs/detect/val_fusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    save_dir.mkdir(parents=True, exist_ok=True)
    validator.save_dir = save_dir

    # Initialize metrics
    validator.init_metrics(model.model)

    # Run the actual validation loop
    validator.run_callbacks('on_val_start')

    bar = validator.dataloader
    validator.jdict = []

    for batch_i, batch in enumerate(bar):
        validator.run_callbacks('on_val_batch_start')
        validator.batch_i = batch_i

        # Preprocess batch
        batch = validator.preprocess(batch)

        # Inference - direct model call
        with torch.no_grad():
            preds = model.model(batch['img'])

        # Postprocess predictions
        preds = validator.postprocess(preds)

        # Update metrics
        validator.update_metrics(preds, batch)

        validator.run_callbacks('on_val_batch_end')

        if batch_i % 20 == 0:
            print(f"  Processed batch {batch_i + 1}/{len(validator.dataloader)}")

    # Finalize metrics
    stats = validator.get_stats()
    if hasattr(validator, 'check_stats'):
        validator.check_stats(stats)
    validator.finalize_metrics()
    validator.print_results()
    validator.run_callbacks('on_val_end')

    # Save plots if enabled
    if validator.args.plots:
        validator.plot_val_samples(batch, batch_i)
        validator.plot_predictions(batch, preds, batch_i)

    # Get metrics object
    metrics = validator.metrics

    # Extract results
    results = extract_metrics_from_validator(validator)

    # Measure inference latency
    print()
    print("Measuring inference latency...")
    latency_results = measure_inference_latency(model, imgsz=640, device=device_obj)
    results["latency"] = latency_results

    # Print results
    print_results(results)

    # Save results
    if save_results:
        save_evaluation_results(results, weights_path, validator.save_dir)

    return results


def extract_metrics_from_validator(validator):
    """Extract metrics from validator after validation."""
    results = {
        "overall": {},
        "per_class": {},
        "confusion_matrix": None
    }

    metrics = validator.metrics

    # Overall metrics
    results["overall"]["mAP50"] = float(metrics.box.map50)
    results["overall"]["mAP50-95"] = float(metrics.box.map)
    results["overall"]["precision"] = float(metrics.box.mp)
    results["overall"]["recall"] = float(metrics.box.mr)

    # Per-class metrics
    ap50_per_class = metrics.box.ap50
    ap_per_class = metrics.box.ap

    # Get per-class precision and recall
    p_per_class = metrics.box.p if hasattr(metrics.box, 'p') else None
    r_per_class = metrics.box.r if hasattr(metrics.box, 'r') else None

    # Get GT counts from confusion matrix if available
    num_gt_per_class = None
    if hasattr(validator, 'confusion_matrix') and validator.confusion_matrix is not None:
        cm = validator.confusion_matrix.matrix
        if cm.shape[0] > len(CLASS_NAMES):
            num_gt_per_class = cm[:len(CLASS_NAMES), :].sum(axis=1)

    for i, class_name in enumerate(CLASS_NAMES):
        if i < len(ap50_per_class):
            class_data = {
                "AP50": float(ap50_per_class[i]),
                "AP50-95": float(ap_per_class[i]) if i < len(ap_per_class) else 0.0,
            }
            if p_per_class is not None and i < len(p_per_class):
                class_data["precision"] = float(p_per_class[i])
            else:
                class_data["precision"] = 0.0
            if r_per_class is not None and i < len(r_per_class):
                class_data["recall"] = float(r_per_class[i])
            else:
                class_data["recall"] = 0.0
            if num_gt_per_class is not None and i < len(num_gt_per_class):
                class_data["num_gt"] = int(num_gt_per_class[i])
            else:
                class_data["num_gt"] = 0

            results["per_class"][class_name] = class_data

    # Confusion matrix
    if hasattr(validator, 'confusion_matrix') and validator.confusion_matrix is not None:
        results["confusion_matrix"] = validator.confusion_matrix.matrix

    return results


def print_results(results):
    """Print evaluation results."""
    print()
    print("=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print("\n--- Overall Metrics ---")
    print(f"  mAP@0.5:      {results['overall']['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {results['overall']['mAP50-95']:.4f}")
    print(f"  Precision:    {results['overall']['precision']:.4f}")
    print(f"  Recall:       {results['overall']['recall']:.4f}")

    # Print latency if available
    if "latency" in results:
        lat = results["latency"]
        print("\n--- Inference Latency ---")
        print(f"  Mean:         {lat['mean_ms']:.2f} ms")
        print(f"  Std:          {lat['std_ms']:.2f} ms")
        print(f"  Min:          {lat['min_ms']:.2f} ms")
        print(f"  Max:          {lat['max_ms']:.2f} ms")
        print(f"  Median:       {lat['median_ms']:.2f} ms")
        print(f"  FPS:          {lat['fps']:.1f}")

    print("\n--- Per-Class Metrics ---")
    print(f"  {'Class':<12} {'AP50':>8} {'AP50-95':>8} {'Prec':>8} {'Recall':>8} {'GT':>6}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")

    for class_name, class_metrics in results["per_class"].items():
        ap50 = class_metrics["AP50"]
        ap = class_metrics["AP50-95"]
        prec = class_metrics.get("precision", 0.0)
        rec = class_metrics.get("recall", 0.0)
        num_gt = class_metrics.get("num_gt", 0)
        print(f"  {class_name:<12} {ap50:>8.4f} {ap:>8.4f} {prec:>8.4f} {rec:>8.4f} {num_gt:>6}")

    print()


# =============================================================================
# PLOTTING
# =============================================================================

def plot_confusion_matrix(confusion_matrix, class_names, output_path, normalize=True):
    """Plot and save confusion matrix."""
    if confusion_matrix is None:
        print("Warning: No confusion matrix available")
        return

    labels = class_names + ["background"]

    fig, ax = plt.subplots(figsize=(12, 10))

    if normalize:
        cm_normalized = confusion_matrix.astype('float')
        row_sums = cm_normalized.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_normalized = cm_normalized / row_sums
        data = cm_normalized
        fmt = '.2f'
        title = "Normalized Confusion Matrix (Fusion Model)"
    else:
        data = confusion_matrix.astype(int)
        fmt = 'd'
        title = "Confusion Matrix - Counts (Fusion Model)"

    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        square=True,
        cbar_kws={'shrink': 0.8}
    )

    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('Actual Class', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_metrics_bar_chart(results, output_path):
    """Plot per-class AP as bar chart."""
    class_names = list(results["per_class"].keys())
    ap50_values = [results["per_class"][c]["AP50"] for c in class_names]
    ap_values = [results["per_class"][c]["AP50-95"] for c in class_names]

    x = np.arange(len(class_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - width/2, ap50_values, width, label='AP@0.5', color='steelblue')
    bars2 = ax.bar(x + width/2, ap_values, width, label='AP@0.5:0.95', color='darkorange')

    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Average Precision', fontsize=12)
    ax.set_title('Per-Class Average Precision (Fusion Model)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.0)

    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    ax.axhline(y=results["overall"]["mAP50"], color='steelblue', linestyle='--',
               alpha=0.7, label=f'mAP@0.5: {results["overall"]["mAP50"]:.3f}')
    ax.axhline(y=results["overall"]["mAP50-95"], color='darkorange', linestyle='--',
               alpha=0.7, label=f'mAP@0.5:0.95: {results["overall"]["mAP50-95"]:.3f}')

    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_overall_metrics(results, output_path):
    """Plot overall metrics as horizontal bar chart."""
    metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
    values = [
        results["overall"]["mAP50"],
        results["overall"]["mAP50-95"],
        results["overall"]["precision"],
        results["overall"]["recall"]
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ['steelblue', 'darkorange', 'forestgreen', 'firebrick']
    bars = ax.barh(metrics, values, color=colors)

    ax.set_xlabel('Score', fontsize=12)
    ax.set_title('Overall Fusion Model Performance', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.0)

    for bar, val in zip(bars, values):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=10)

    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


# =============================================================================
# SAVE RESULTS
# =============================================================================

def save_evaluation_results(results, weights_path, validator_save_dir=None):
    """Save all evaluation results."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = weights_path.parent.parent.name
    eval_dir = OUTPUT_DIR / f"{model_name}_fusion_{timestamp}"
    eval_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    print(f"Output directory: {eval_dir}")
    print()

    # Save metrics as JSON
    metrics_file = eval_dir / "metrics.json"
    metrics_to_save = {
        "model": str(weights_path),
        "modality": "fusion (RGB+IR)",
        "timestamp": timestamp,
        "overall": results["overall"],
        "per_class": results["per_class"]
    }
    if "latency" in results:
        metrics_to_save["latency"] = results["latency"]
    with open(metrics_file, 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"Saved: {metrics_file}")

    # Save text report
    report_file = eval_dir / "evaluation_report.txt"
    with open(report_file, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("FUSION MODEL EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Model: {weights_path}\n")
        f.write(f"Modality: RGB+IR Fusion (4-channel)\n")
        f.write(f"Timestamp: {timestamp}\n\n")

        f.write("-" * 70 + "\n")
        f.write("OVERALL METRICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"mAP@0.5:      {results['overall']['mAP50']:.4f}\n")
        f.write(f"mAP@0.5:0.95: {results['overall']['mAP50-95']:.4f}\n")
        f.write(f"Precision:    {results['overall']['precision']:.4f}\n")
        f.write(f"Recall:       {results['overall']['recall']:.4f}\n\n")

        # Add latency section
        if "latency" in results:
            lat = results["latency"]
            f.write("-" * 70 + "\n")
            f.write("INFERENCE LATENCY\n")
            f.write("-" * 70 + "\n")
            f.write(f"Mean:         {lat['mean_ms']:.2f} ms\n")
            f.write(f"Std:          {lat['std_ms']:.2f} ms\n")
            f.write(f"Min:          {lat['min_ms']:.2f} ms\n")
            f.write(f"Max:          {lat['max_ms']:.2f} ms\n")
            f.write(f"Median:       {lat['median_ms']:.2f} ms\n")
            f.write(f"FPS:          {lat['fps']:.1f}\n\n")

        f.write("-" * 70 + "\n")
        f.write("PER-CLASS METRICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Class':<12} {'AP50':>8} {'AP50-95':>8} {'Prec':>8} {'Recall':>8} {'GT':>6}\n")
        f.write(f"{'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}\n")
        for class_name, class_metrics in results["per_class"].items():
            ap50 = class_metrics['AP50']
            ap = class_metrics['AP50-95']
            prec = class_metrics.get('precision', 0.0)
            rec = class_metrics.get('recall', 0.0)
            num_gt = class_metrics.get('num_gt', 0)
            f.write(f"{class_name:<12} {ap50:>8.4f} {ap:>8.4f} {prec:>8.4f} {rec:>8.4f} {num_gt:>6}\n")

    print(f"Saved: {report_file}")

    # Plot confusion matrices
    if results["confusion_matrix"] is not None:
        plot_confusion_matrix(
            results["confusion_matrix"],
            CLASS_NAMES,
            eval_dir / "confusion_matrix_normalized.png",
            normalize=True
        )
        plot_confusion_matrix(
            results["confusion_matrix"],
            CLASS_NAMES,
            eval_dir / "confusion_matrix_counts.png",
            normalize=False
        )

    # Plot per-class AP
    plot_metrics_bar_chart(results, eval_dir / "per_class_ap.png")

    # Plot overall metrics
    plot_overall_metrics(results, eval_dir / "overall_metrics.png")

    # Copy Ultralytics-generated plots if available
    if validator_save_dir and Path(validator_save_dir).exists():
        import shutil
        for plot_file in Path(validator_save_dir).glob("*.png"):
            shutil.copy(plot_file, eval_dir / f"ultralytics_{plot_file.name}")
            print(f"Copied: {plot_file.name}")

    print()
    print(f"All results saved to: {eval_dir}")

    return eval_dir


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RGB+IR Fusion model on validation set",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic evaluation
    python fusion/evaluate_fusion.py --weights runs/fusion_test_5ep/weights/best.pt

    # With custom thresholds
    python fusion/evaluate_fusion.py --weights runs/fusion_test_5ep/weights/best.pt --conf 0.5 --iou 0.6

    # Smaller batch size (for GPU memory issues)
    python fusion/evaluate_fusion.py --weights runs/fusion_test_5ep/weights/best.pt --batch 8
        """
    )

    parser.add_argument(
        "--weights", "-w",
        type=str,
        required=True,
        help="Path to model weights (best.pt)"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold (default: 0.001 for proper mAP computation)"
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.6,
        help="IoU threshold for NMS (default: 0.6, matches Ultralytics val default)"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16)"
    )

    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Dataset YAML path (default: fusion/fusion_dataset.yaml)"
    )

    parser.add_argument(
        "--ir-root",
        type=str,
        default=None,
        help="IR images root directory (default: RGBT-Tiny_YOLO_rgb_ir/ir)"
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to files"
    )

    args = parser.parse_args()

    evaluate_model(
        weights_path=args.weights,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        batch_size=args.batch,
        save_results=not args.no_save,
        data_yaml=args.data,
        ir_root=args.ir_root,
    )


if __name__ == "__main__":
    main()
