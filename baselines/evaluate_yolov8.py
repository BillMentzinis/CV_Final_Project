"""
YOLOv8 Model Evaluation Script

Evaluate trained YOLOv8 models on the validation set.
Produces confusion matrices, per-class metrics, and overall performance metrics.

Usage:
    python evaluate_yolov8.py --model runs/yolov8n_rgb_scratch_v2/weights/best.pt --modality rgb
    python evaluate_yolov8.py --model runs/yolov8n_ir_scratch/weights/best.pt --modality ir
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO


# =============================================================================
# CONFIGURATION
# =============================================================================

# Dataset paths
BASE_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets")
YOLO_DATASET_DIR = BASE_DIR / "RGBT-Tiny_YOLO_rgb_ir"

# Output directory for evaluation results
OUTPUT_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\evaluation_results")

# Class names (from dataset.yaml)
CLASS_NAMES = ["ship", "car", "cyclist", "pedestrian", "bus", "drone", "plane"]


def get_data_yaml(modality):
    """Get the dataset YAML path for the specified modality."""
    day_night_modalities = {
        "val_day", "val_night", "val_day_ir", "val_night_ir",
        "val_day_full", "val_night_full", "val_day_ir_full", "val_night_ir_full",
    }
    if modality in day_night_modalities:
        return BASE_DIR / f"{modality}_dataset.yaml"
    return YOLO_DATASET_DIR / f"{modality}_dataset.yaml"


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

    # Create dummy 3-channel input (standard RGB)
    dummy_input = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.float32)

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


def evaluate_model(model_path, modality="rgb", conf_threshold=0.001, iou_threshold=0.6, save_results=True):
    """
    Evaluate a trained YOLOv8 model on the validation set.

    Args:
        model_path: Path to the trained model weights
        modality: Dataset modality ("rgb" or "ir")
        conf_threshold: Confidence threshold for detections
        iou_threshold: IoU threshold for NMS
        save_results: Whether to save plots and metrics to files

    Returns:
        dict: Dictionary containing all evaluation metrics
    """
    model_path = Path(model_path)
    data_yaml = get_data_yaml(modality)

    # Validate inputs
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    print("=" * 70)
    print("YOLOv8 Model Evaluation")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Dataset: {data_yaml}")
    print(f"Modality: {modality.upper()}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IoU threshold: {iou_threshold}")
    print()

    # Load model
    model = YOLO(str(model_path))

    # Run validation
    print("Running validation...")
    print("-" * 70)
    metrics = model.val(
        data=str(data_yaml),
        conf=conf_threshold,
        iou=iou_threshold,
        plots=True,  # Generate built-in plots
        save_json=True,  # Save predictions in COCO format
        verbose=True
    )

    # Extract metrics
    results = extract_metrics(metrics)

    # Measure inference latency
    print()
    print("Measuring inference latency...")
    latency_results = measure_inference_latency(model, imgsz=640)
    results["latency"] = latency_results

    # Print results
    print_results(results)

    # Save results if requested
    if save_results:
        save_evaluation_results(results, model_path, modality)

    return results


def extract_metrics(metrics):
    """Extract relevant metrics from YOLO validation results."""
    results = {
        "overall": {},
        "per_class": {},
        "confusion_matrix": None
    }

    # Overall metrics
    results["overall"]["mAP50"] = float(metrics.box.map50)
    results["overall"]["mAP50-95"] = float(metrics.box.map)
    results["overall"]["precision"] = float(metrics.box.mp)
    results["overall"]["recall"] = float(metrics.box.mr)

    # Per-class metrics
    # metrics.box.ap50 contains AP50 for each class
    # metrics.box.ap contains AP50-95 for each class
    ap50_per_class = metrics.box.ap50
    ap_per_class = metrics.box.ap

    # Get per-class precision and recall
    # metrics.box.p and metrics.box.r contain per-class values
    p_per_class = metrics.box.p if hasattr(metrics.box, 'p') else None
    r_per_class = metrics.box.r if hasattr(metrics.box, 'r') else None

    # Get number of ground truths per class if available
    # This is typically in metrics.box.nc or can be derived from confusion matrix
    num_gt_per_class = None
    if hasattr(metrics, 'confusion_matrix') and metrics.confusion_matrix is not None:
        # Sum of each row (excluding background) gives GT counts
        cm = metrics.confusion_matrix.matrix
        if cm.shape[0] > len(CLASS_NAMES):
            num_gt_per_class = cm[:len(CLASS_NAMES), :].sum(axis=1)

    for i, class_name in enumerate(CLASS_NAMES):
        if i < len(ap50_per_class):
            class_data = {
                "AP50": float(ap50_per_class[i]),
                "AP50-95": float(ap_per_class[i]) if i < len(ap_per_class) else 0.0,
            }
            # Add per-class precision
            if p_per_class is not None and i < len(p_per_class):
                class_data["precision"] = float(p_per_class[i])
            else:
                class_data["precision"] = 0.0
            # Add per-class recall
            if r_per_class is not None and i < len(r_per_class):
                class_data["recall"] = float(r_per_class[i])
            else:
                class_data["recall"] = 0.0
            # Add GT count
            if num_gt_per_class is not None and i < len(num_gt_per_class):
                class_data["num_gt"] = int(num_gt_per_class[i])
            else:
                class_data["num_gt"] = 0

            results["per_class"][class_name] = class_data

    # Get confusion matrix if available
    if hasattr(metrics, 'confusion_matrix') and metrics.confusion_matrix is not None:
        results["confusion_matrix"] = metrics.confusion_matrix.matrix

    return results


def print_results(results):
    """Print evaluation results in a formatted table."""
    print()
    print("=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    # Overall metrics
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

    # Per-class metrics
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


def plot_confusion_matrix(confusion_matrix, class_names, output_path, normalize=True):
    """
    Plot and save a confusion matrix.

    Args:
        confusion_matrix: The confusion matrix array
        class_names: List of class names
        output_path: Path to save the plot
        normalize: Whether to normalize the matrix
    """
    if confusion_matrix is None:
        print("Warning: No confusion matrix available")
        return

    # Add background class name
    labels = class_names + ["background"]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    if normalize:
        # Normalize by row (actual class)
        cm_normalized = confusion_matrix.astype('float')
        row_sums = cm_normalized.sum(axis=1, keepdims=True)
        # Avoid division by zero
        row_sums[row_sums == 0] = 1
        cm_normalized = cm_normalized / row_sums
        data = cm_normalized
        fmt = '.2f'
        title = "Normalized Confusion Matrix"
    else:
        data = confusion_matrix.astype(int)
        fmt = 'd'
        title = "Confusion Matrix (Counts)"

    # Plot heatmap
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

    # Rotate x labels for readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def plot_metrics_bar_chart(results, output_path):
    """
    Plot per-class AP metrics as a bar chart.

    Args:
        results: Dictionary containing evaluation results
        output_path: Path to save the plot
    """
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
    ax.set_title('Per-Class Average Precision', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.0)

    # Add value labels on bars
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

    # Add overall mAP lines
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
    """
    Plot overall metrics as a horizontal bar chart.

    Args:
        results: Dictionary containing evaluation results
        output_path: Path to save the plot
    """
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
    ax.set_title('Overall Model Performance', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.0)

    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=10)

    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved: {output_path}")


def save_evaluation_results(results, model_path, modality):
    """Save all evaluation results to files."""
    # Create output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = model_path.parent.parent.name
    eval_dir = OUTPUT_DIR / f"{model_name}_{modality}_{timestamp}"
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
        "model": str(model_path),
        "modality": modality,
        "timestamp": timestamp,
        "overall": results["overall"],
        "per_class": results["per_class"]
    }
    if "latency" in results:
        metrics_to_save["latency"] = results["latency"]
    with open(metrics_file, 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"Saved: {metrics_file}")

    # Save metrics as text report
    report_file = eval_dir / "evaluation_report.txt"
    with open(report_file, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("YOLOv8 MODEL EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Modality: {modality.upper()}\n")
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
        # Normalized confusion matrix
        plot_confusion_matrix(
            results["confusion_matrix"],
            CLASS_NAMES,
            eval_dir / "confusion_matrix_normalized.png",
            normalize=True
        )

        # Raw counts confusion matrix
        plot_confusion_matrix(
            results["confusion_matrix"],
            CLASS_NAMES,
            eval_dir / "confusion_matrix_counts.png",
            normalize=False
        )

    # Plot per-class AP bar chart
    plot_metrics_bar_chart(results, eval_dir / "per_class_ap.png")

    # Plot overall metrics
    plot_overall_metrics(results, eval_dir / "overall_metrics.png")

    print()
    print(f"All results saved to: {eval_dir}")

    return eval_dir


def compare_models(model_paths, modalities, output_path=None):
    """
    Compare multiple models side by side.

    Args:
        model_paths: List of model weight paths
        modalities: List of modalities for each model
        output_path: Path to save comparison plot
    """
    if len(model_paths) != len(modalities):
        raise ValueError("Number of models must match number of modalities")

    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    all_results = []
    model_names = []

    for model_path, modality in zip(model_paths, modalities):
        model_path = Path(model_path)
        model_name = f"{model_path.parent.parent.name} ({modality})"
        model_names.append(model_name)

        print(f"\nEvaluating: {model_name}")
        results = evaluate_model(model_path, modality, save_results=False)
        all_results.append(results)

    # Create comparison plot
    if output_path is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / "model_comparison.png"

    metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
    x = np.arange(len(metrics))
    width = 0.8 / len(model_names)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (name, results) in enumerate(zip(model_names, all_results)):
        values = [
            results["overall"]["mAP50"],
            results["overall"]["mAP50-95"],
            results["overall"]["precision"],
            results["overall"]["recall"]
        ]
        offset = (i - len(model_names)/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nComparison plot saved to: {output_path}")

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv8 model on validation set",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Evaluate RGB model
    python evaluate_yolov8.py --model runs/yolov8n_rgb_scratch_v2/weights/best.pt --modality rgb

    # Evaluate IR model
    python evaluate_yolov8.py --model runs/yolov8n_ir_scratch/weights/best.pt --modality ir

    # Evaluate with custom thresholds
    python evaluate_yolov8.py --model runs/yolov8n_rgb_scratch_v2/weights/best.pt --modality rgb --conf 0.5 --iou 0.6

    # Compare multiple models
    python evaluate_yolov8.py --compare \\
        --model runs/yolov8n_rgb_scratch_v2/weights/best.pt runs/yolov8n_ir_scratch/weights/best.pt \\
        --modality rgb ir
        """
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        nargs='+',
        required=True,
        help="Path(s) to model weights"
    )

    parser.add_argument(
        "--modality",
        type=str,
        nargs='+',
        default=["rgb"],
        choices=["rgb", "ir", "val_day", "val_night", "val_day_ir", "val_night_ir",
                 "val_day_full", "val_night_full", "val_day_ir_full", "val_night_ir_full"],
        help="Dataset modality (rgb or ir)"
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
        "--compare",
        action="store_true",
        help="Compare multiple models"
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to files"
    )

    args = parser.parse_args()

    # Expand modality list if single value given for multiple models
    if len(args.modality) == 1 and len(args.model) > 1:
        args.modality = args.modality * len(args.model)

    if args.compare and len(args.model) > 1:
        # Compare multiple models
        compare_models(args.model, args.modality)
    else:
        # Evaluate single model
        evaluate_model(
            model_path=args.model[0],
            modality=args.modality[0],
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            save_results=not args.no_save
        )


if __name__ == "__main__":
    main()
