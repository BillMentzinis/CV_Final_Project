"""
Mid-Level Fusion Evaluation Script
==================================
Evaluates trained mid-level fusion models on the validation set
using Ultralytics' optimized validation pipeline.

Usage:
    python eval_mid_fusion.py --weights path/to/best.pt --fusion-type mlp
    python eval_mid_fusion.py --weights path/to/best.pt --fusion-type mlp --visualize
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict
from datetime import datetime
import time

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

# Add project paths
FILE = Path(__file__).resolve()
ROOT = FILE.parent
PROJECT_ROOT = FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import LOGGER
from ultralytics.utils.nms import non_max_suppression

# Local imports
from mid_fusion_model import MidFusionYOLOv8

# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_ROOT = PROJECT_ROOT / "Datasets" / "RGBT-Tiny_YOLO_rgb_ir"
RGB_ROOT = DATASET_ROOT / "rgb"
IR_ROOT = DATASET_ROOT / "ir"
DATA_YAML = ROOT.parent / "fusion" / "fusion_dataset.yaml"

OUTPUT_DIR = PROJECT_ROOT / "evaluation_results"

NC = 7
CLASS_NAMES = ['ship', 'car', 'cyclist', 'pedestrian', 'bus', 'drone', 'plane']

# Global IR root
_IR_ROOT = None


# =============================================================================
# 6-CHANNEL DATASET (same as training script)
# =============================================================================

class MidFusionYOLODataset(YOLODataset):
    """YOLO dataset that loads paired RGB+IR images as 6-channel tensors."""

    def __init__(self, *args, ir_root=None, **kwargs):
        self.ir_root = Path(ir_root) if ir_root else None
        super().__init__(*args, **kwargs)

    def load_image(self, i, rect_mode=True):
        im = self.ims[i]
        if im is None:
            im_file = self.im_files[i]
            im, hw_orig, hw_resized = self._load_fused_image(im_file, rect_mode)
            self.ims[i] = im
            self.im_hw0[i] = hw_orig
            self.im_hw[i] = hw_resized
        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def _load_fused_image(self, im_file, rect_mode=True):
        im = cv2.imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image not found: {im_file}")
        h0, w0 = im.shape[:2]
        ir_im = self._load_ir_image(im_file, (h0, w0))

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
        if self.ir_root is None:
            return np.zeros((*shape, 3), dtype=np.uint8)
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
        ir_im = cv2.imread(str(ir_path))
        if ir_im is None:
            ir_gray = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
            if ir_gray is not None:
                ir_im = cv2.cvtColor(ir_gray, cv2.COLOR_GRAY2BGR)
            else:
                return np.zeros((*shape, 3), dtype=np.uint8)
        return ir_im


# =============================================================================
# MODEL WRAPPER (same as training script)
# =============================================================================

class MidFusionModelWrapper(nn.Module):
    """Wraps MidFusionYOLOv8 for Ultralytics compatibility."""

    def __init__(self, mid_fusion_model: MidFusionYOLOv8):
        super().__init__()
        self.mid_fusion = mid_fusion_model
        self.nc = mid_fusion_model.nc
        self.names = {i: name for i, name in enumerate(CLASS_NAMES)}
        self.args = mid_fusion_model.args
        if hasattr(mid_fusion_model, 'detect'):
            self.stride = mid_fusion_model.detect.stride
        else:
            self.stride = torch.tensor([8., 16., 32.])
        self.yaml = {'channels': 6, 'nc': self.nc}

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            imgs = x['img']
            rgb = imgs[:, :3, :, :]
            ir = imgs[:, 3:6, :, :]
            return self.mid_fusion(rgb, ir)
        rgb = x[:, :3, :, :]
        ir = x[:, 3:6, :, :]
        return self.mid_fusion(rgb, ir)

    @property
    def model(self):
        return self.mid_fusion.model

    def fuse(self, verbose=False):
        return self

    def warmup(self, imgsz):
        """Warmup with correct 6-channel input."""
        im = torch.empty(*imgsz, dtype=torch.float32, device=next(self.parameters()).device)
        self.forward(im)


# =============================================================================
# CUSTOM VALIDATOR
# =============================================================================

class MidFusionDetectionValidator(DetectionValidator):
    """Validator for 6-channel mid-fusion model."""

    def __init__(self, *args, ir_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ir_root = ir_root

    def build_dataset(self, img_path, mode="val", batch=None):
        gs = max(int(self.model.stride.max() if hasattr(self.model, 'stride') else 32), 32)
        ir_root = self.ir_root
        if ir_root is None:
            img_path_str = str(img_path)
            if 'rgb' in img_path_str:
                ir_base = img_path_str.replace('/rgb/', '/ir/').replace('\\rgb\\', '\\ir\\')
                ir_root = Path(ir_base).parent.parent
        return MidFusionYOLODataset(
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

    def __call__(self, trainer=None, model=None):
        """Override to handle our custom model directly (skip AutoBackend)."""
        self.training = False
        self.device = next(model.parameters()).device
        self.args.half = False
        model.eval()

        # Set model on validator
        self.model = model

        # Load data config if not already set
        if self.data is None:
            self.data = check_det_dataset(self.args.data)

        # Build dataloader
        self.dataloader = self.dataloader or self.get_dataloader(
            self.data.get(self.args.split, self.args.split), self.args.batch
        )

        # Run validation
        self.init_metrics(model)

        with torch.no_grad():
            for batch_i, batch in enumerate(self.dataloader):
                # Preprocess
                batch = self.preprocess(batch)

                # Inference
                preds = model(batch['img'])

                # Postprocess
                preds = self.postprocess(preds)

                # Update metrics
                self.update_metrics(preds, batch)

        stats = self.get_stats()
        self.print_results()

        return stats


# =============================================================================
# LOAD MODEL FROM CHECKPOINT
# =============================================================================

def load_model(weights_path: str, fusion_type: str, device: torch.device) -> MidFusionModelWrapper:
    """Load model from checkpoint (handles both Ultralytics and custom formats)."""
    print(f"Loading weights from {weights_path}...")

    # weights_only=False needed to unpickle custom nn.Module objects
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)

    print(f"Checkpoint keys: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else type(checkpoint)}")
    saved_model = checkpoint.get('model', None) if isinstance(checkpoint, dict) else None
    print(f"checkpoint['model'] type: {type(saved_model)}")

    # Try Ultralytics format: model object saved directly (pickled nn.Module)
    if saved_model is not None and hasattr(saved_model, 'mid_fusion'):
        print("Loaded mid-fusion model object from Ultralytics checkpoint")
        saved_model = saved_model.float()  # Ultralytics saves as half
        wrapped = MidFusionModelWrapper(saved_model.mid_fusion)
        return wrapped.to(device)

    # Try EMA model (Ultralytics also saves an EMA copy)
    ema_model = checkpoint.get('ema', None) if isinstance(checkpoint, dict) else None
    if ema_model is not None and hasattr(ema_model, 'mid_fusion'):
        print("Loaded mid-fusion EMA model from Ultralytics checkpoint")
        ema_model = ema_model.float()
        wrapped = MidFusionModelWrapper(ema_model.mid_fusion)
        return wrapped.to(device)

    # Extract state_dict from whatever format we have
    state_dict = None
    if saved_model is not None and hasattr(saved_model, 'state_dict'):
        state_dict = saved_model.float().state_dict()
        print(f"Extracted state_dict from model object ({len(state_dict)} keys)")
    elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif isinstance(saved_model, dict):
        state_dict = saved_model
    elif isinstance(checkpoint, dict):
        # Last resort: checkpoint itself might be a state_dict
        state_dict = checkpoint

    if state_dict is None:
        raise RuntimeError(f"Cannot extract weights from checkpoint: {type(checkpoint)}")

    # Print first few keys for debugging
    keys = list(state_dict.keys())[:5]
    print(f"State dict sample keys: {keys}")

    # Create fresh model and load weights
    model = MidFusionYOLOv8(nc=NC, fusion_type=fusion_type)

    # Try to load state dict - handle wrapper prefix
    try:
        model.load_state_dict(state_dict, strict=True)
        print("Loaded state dict directly into MidFusionYOLOv8")
    except RuntimeError:
        # Try stripping wrapper prefix (mid_fusion.)
        unwrapped = {}
        for k, v in state_dict.items():
            if k.startswith('mid_fusion.'):
                unwrapped[k[len('mid_fusion.'):]] = v
            else:
                unwrapped[k] = v
        try:
            model.load_state_dict(unwrapped, strict=True)
            print("Loaded state dict (stripped wrapper prefix)")
        except RuntimeError as e:
            print(f"ERROR: Failed to load weights: {e}")
            raise

    wrapped = MidFusionModelWrapper(model)
    return wrapped.to(device)


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_predictions(
    model: nn.Module,
    dataloader,
    device: torch.device,
    save_dir: Path,
    conf_thres: float = 0.25,
    iou_thres: float = 0.5,
    max_images: int = 20,
):
    """Visualize predictions on sample images."""
    model.eval()
    save_dir.mkdir(parents=True, exist_ok=True)

    colors = [
        (255, 0, 0),    # ship - red
        (0, 255, 0),    # car - green
        (0, 0, 255),    # cyclist - blue
        (255, 255, 0),  # pedestrian - yellow
        (255, 0, 255),  # bus - magenta
        (0, 255, 255),  # drone - cyan
        (128, 128, 0),  # plane - olive
    ]

    count = 0
    for batch in dataloader:
        if count >= max_images:
            break

        imgs = batch['img'].to(device)
        rgb = imgs[:, :3, :, :]
        ir = imgs[:, 3:6, :, :]

        with torch.no_grad():
            preds = model.mid_fusion(rgb, ir)
            preds = non_max_suppression(preds, conf_thres, iou_thres)

        for i, pred in enumerate(preds):
            if count >= max_images:
                break

            # Get RGB image for display
            img = imgs[i, :3].cpu().permute(1, 2, 0).numpy() * 255
            img = img.astype(np.uint8)[:, :, ::-1].copy()  # RGB to BGR

            # Draw predictions
            for det in pred:
                x1, y1, x2, y2 = det[:4].cpu().numpy().astype(int)
                conf = det[4].cpu().item()
                cls_id = int(det[5].cpu().item())

                color = colors[cls_id % len(colors)]
                label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            save_path = save_dir / f"pred_{count:04d}.jpg"
            cv2.imwrite(str(save_path), img)
            count += 1

    print(f"Saved {count} visualizations to {save_dir}")


# =============================================================================
# LATENCY MEASUREMENT
# =============================================================================

def measure_inference_latency(model, imgsz=640, num_warmup=10, num_runs=100, device=None):
    """
    Measure inference latency with proper GPU warmup and synchronization.

    Returns:
        Dictionary with latency statistics (in milliseconds)
    """
    if device is None:
        device = next(model.parameters()).device

    # Create dummy 6-channel input (RGB 3ch + IR 3ch)
    dummy_input = torch.randn(1, 6, imgsz, imgsz, device=device, dtype=torch.float32)

    model.eval()

    # GPU warmup
    print(f"  Warming up ({num_warmup} iterations)...")
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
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
            _ = model(dummy_input)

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
# METRICS EXTRACTION
# =============================================================================

def extract_metrics_from_validator(validator):
    """Extract structured metrics from validator after validation."""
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


# =============================================================================
# PRINT RESULTS
# =============================================================================

def print_results(results):
    """Print evaluation results in formatted output."""
    print()
    print("=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print("\n--- Overall Metrics ---")
    print(f"  mAP@0.5:      {results['overall']['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {results['overall']['mAP50-95']:.4f}")
    print(f"  Precision:    {results['overall']['precision']:.4f}")
    print(f"  Recall:       {results['overall']['recall']:.4f}")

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
        title = "Normalized Confusion Matrix (Mid-Fusion Model)"
    else:
        data = confusion_matrix.astype(int)
        fmt = 'd'
        title = "Confusion Matrix - Counts (Mid-Fusion Model)"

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
    ax.set_title('Per-Class Average Precision (Mid-Fusion Model)', fontsize=14, fontweight='bold')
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
    ax.set_title('Overall Mid-Fusion Model Performance', fontsize=14, fontweight='bold')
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

def save_evaluation_results(results, weights_path, fusion_type, modality="full_val"):
    """Save all evaluation results (JSON, text report, plots)."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = weights_path.parent.parent.name
    eval_dir = OUTPUT_DIR / f"{model_name}_mid_fusion_{modality}_{timestamp}"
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
        "modality": "mid-fusion (RGB+IR dual-backbone)",
        "fusion_type": fusion_type,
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
        f.write("MID-LEVEL FUSION MODEL EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Model: {weights_path}\n")
        f.write(f"Modality: RGB+IR Mid-Level Fusion (6-channel, dual-backbone)\n")
        f.write(f"Fusion Type: {fusion_type}\n")
        f.write(f"Timestamp: {timestamp}\n\n")

        f.write("-" * 70 + "\n")
        f.write("OVERALL METRICS\n")
        f.write("-" * 70 + "\n")
        f.write(f"mAP@0.5:      {results['overall']['mAP50']:.4f}\n")
        f.write(f"mAP@0.5:0.95: {results['overall']['mAP50-95']:.4f}\n")
        f.write(f"Precision:    {results['overall']['precision']:.4f}\n")
        f.write(f"Recall:       {results['overall']['recall']:.4f}\n\n")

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

    print()
    print(f"All results saved to: {eval_dir}")

    return eval_dir


# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Mid-Level Fusion Model')

    parser.add_argument('--weights', type=str, required=True,
                       help='Path to model weights')
    parser.add_argument('--fusion-type', type=str, default='mlp',
                       choices=['channel_attention', 'spatial_attention', 'cross_modal',
                               'mlp', 'concat', 'adaptive'],
                       help='Type of fusion module (must match training)')
    parser.add_argument('--data', type=str, default=str(DATA_YAML),
                       help='Dataset YAML path')
    parser.add_argument('--ir-root', type=str, default=str(IR_ROOT),
                       help='IR images root directory')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Input image size')
    parser.add_argument('--batch', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--workers', type=int, default=4,
                       help='Dataloader workers')
    parser.add_argument('--conf', type=float, default=0.001,
                       help='Confidence threshold (0.001 for proper mAP sweep)')
    parser.add_argument('--iou', type=float, default=0.6,
                       help='IoU threshold for NMS')
    parser.add_argument('--modality', type=str, default='full_val',
                       help='Dataset modality label used in output directory name')
    parser.add_argument('--device', type=str, default='0',
                       help='CUDA device')
    parser.add_argument('--visualize', action='store_true',
                       help='Save visualization images')
    parser.add_argument('--max-vis', type=int, default=20,
                       help='Maximum images to visualize')
    parser.add_argument('--no-save', action='store_true',
                       help="Don't save results to files")

    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():
    global _IR_ROOT

    args = parse_args()
    _IR_ROOT = args.ir_root
    weights_path = Path(args.weights)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset config not found: {args.data}")

    # Setup device
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

    print("=" * 70)
    print("MID-LEVEL FUSION MODEL EVALUATION")
    print("=" * 70)
    print(f"Weights:     {args.weights}")
    print(f"Fusion:      {args.fusion_type}")
    print(f"Dataset:     {args.data}")
    print(f"IR Root:     {args.ir_root}")
    print(f"Conf Thres:  {args.conf}")
    print(f"IoU Thres:   {args.iou}")
    print(f"Batch Size:  {args.batch}")
    print(f"Device:      {device}")
    if torch.cuda.is_available():
        print(f"GPU:         {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    # Load model
    model = load_model(args.weights, args.fusion_type, device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Run Ultralytics validation
    print("\nRunning evaluation with Ultralytics validator...")
    print("-" * 70)
    start_time = time.time()

    validator = MidFusionDetectionValidator(
        args={
            'data': args.data,
            'imgsz': args.imgsz,
            'batch': args.batch,
            'workers': args.workers,
            'conf': args.conf,
            'iou': args.iou,
            'task': 'detect',
            'split': 'val',
            'save_json': False,
            'save_hybrid': False,
            'half': False,
            'plots': False,
            'cache': False,
            'single_cls': False,
            'classes': None,
            'rect': True,
        },
        ir_root=args.ir_root,
    )

    stats = validator(model=model)
    eval_time = time.time() - start_time

    print(f"\nValidation completed in {eval_time:.1f}s")

    # Extract structured metrics
    results = extract_metrics_from_validator(validator)

    # Measure inference latency
    print("\nMeasuring inference latency...")
    latency_results = measure_inference_latency(model, imgsz=args.imgsz, device=device)
    results["latency"] = latency_results

    # Print formatted results
    print_results(results)

    # Save results
    if not args.no_save:
        save_evaluation_results(results, weights_path, args.fusion_type, args.modality)

    # Visualization
    if args.visualize:
        vis_dir = weights_path.parent.parent / 'visualizations'
        print(f"\nSaving visualizations to {vis_dir}...")

        from mid_fusion_dataset import create_dataloader
        val_loader = create_dataloader(
            rgb_root=str(RGB_ROOT),
            ir_root=args.ir_root,
            split='val',
            img_size=args.imgsz,
            batch_size=args.batch,
            num_workers=args.workers,
            augment=False,
            output_mode='concat',
        )
        visualize_predictions(
            model=model,
            dataloader=val_loader,
            device=device,
            save_dir=vis_dir,
            max_images=args.max_vis,
        )


if __name__ == '__main__':
    main()
