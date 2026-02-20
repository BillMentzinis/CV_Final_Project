"""
YOLOv8 Single Image Inference Script

Run inference on a single image using a trained YOLOv8 model.
Displays results with bounding boxes and optionally saves the output.

Usage:
    python inference_yolov8.py --image path/to/image.jpg
    python inference_yolov8.py --image path/to/image.jpg --model path/to/weights.pt
    python inference_yolov8.py --image path/to/image.jpg --conf 0.5 --save
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import cv2


# =============================================================================
# CONFIGURATION
# =============================================================================

# Default model path (best weights from training)
DEFAULT_MODEL = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\runs\yolov8n_rgb_scratch_v2\weights\best.pt")

# Output directory for saved results
OUTPUT_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\inference_results")


def run_inference(image_path, model_path=None, conf_threshold=0.25, save_result=False, show_result=True):
    """
    Run inference on a single image.

    Args:
        image_path: Path to the input image
        model_path: Path to model weights (uses default if None)
        conf_threshold: Confidence threshold for detections (0-1)
        save_result: Whether to save the annotated image
        show_result: Whether to display the result in a window

    Returns:
        results: YOLO results object
    """
    # Resolve paths
    image_path = Path(image_path)
    if model_path is None:
        model_path = DEFAULT_MODEL
    else:
        model_path = Path(model_path)

    # Validate inputs
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print("=" * 60)
    print("YOLOv8 Single Image Inference")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    print(f"Confidence threshold: {conf_threshold}")
    print()

    # Load model
    model = YOLO(str(model_path))

    # Run inference
    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        save=False,  # We'll handle saving manually for more control
        verbose=False
    )

    # Get the first (only) result
    result = results[0]

    # Print detection results
    print("=" * 60)
    print("Detection Results")
    print("=" * 60)

    boxes = result.boxes
    if len(boxes) == 0:
        print("No objects detected.")
    else:
        print(f"Found {len(boxes)} object(s):\n")
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            print(f"  [{i+1}] {cls_name}")
            print(f"      Confidence: {conf:.3f}")
            print(f"      Box (x1,y1,x2,y2): [{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")
            print()

    # Get annotated image
    annotated_img = result.plot()

    # Save result if requested
    if save_result:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / f"{image_path.stem}_result{image_path.suffix}"
        cv2.imwrite(str(output_path), annotated_img)
        print(f"Result saved to: {output_path}")

    # Display result if requested
    if show_result:
        window_name = f"YOLOv8 Inference - {image_path.name}"
        cv2.imshow(window_name, annotated_img)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 inference on a single image",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python inference_yolov8.py --image test.jpg
    python inference_yolov8.py --image test.jpg --model runs/yolov8n_rgb_scratch/weights/best.pt
    python inference_yolov8.py --image test.jpg --conf 0.5 --save --no-show
        """
    )

    parser.add_argument(
        "--image", "-i",
        type=str,
        required=True,
        help="Path to the input image"
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help=f"Path to model weights (default: {DEFAULT_MODEL})"
    )

    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (default: 0.25)"
    )

    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Save the annotated result image"
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display the result window"
    )

    args = parser.parse_args()

    run_inference(
        image_path=args.image,
        model_path=args.model,
        conf_threshold=args.conf,
        save_result=args.save,
        show_result=not args.no_show
    )


if __name__ == "__main__":
    main()
