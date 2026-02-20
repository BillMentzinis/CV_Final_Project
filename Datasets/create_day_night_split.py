"""
Create Full Day/Night Validation Splits

Uses the existing small val_day/val_night subsets (50 images each) to identify
which video IDs are day vs night, then auto-classifies any remaining unknown
sequences by their mean RGB brightness (night = dark, day = bright).
The brightness threshold is calibrated from the known examples.

The filename list is derived from the RGB val set and applied identically to
the IR val set, so both modalities contain exactly the same frames.

Output directories:
    Datasets/val_day_full/     - all RGB day validation images + labels
    Datasets/val_night_full/   - all RGB night validation images + labels
    Datasets/val_day_ir_full/  - all IR day validation images + labels
    Datasets/val_night_ir_full/- all IR night validation images + labels

Usage:
    python Datasets/create_day_night_split.py
"""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets")
YOLO_DIR = BASE_DIR / "RGBT-Tiny_YOLO_rgb_ir"

# Existing small subsets used to determine day/night video IDs
SEED_DAY_RGB = BASE_DIR / "val_day" / "images"
SEED_NIGHT_RGB = BASE_DIR / "val_night" / "images"

# Full validation image+label dirs
FULL_RGB_IMAGES = YOLO_DIR / "rgb" / "val" / "images"
FULL_RGB_LABELS = YOLO_DIR / "rgb" / "val" / "labels"
FULL_IR_IMAGES = YOLO_DIR / "ir" / "val" / "images"
FULL_IR_LABELS = YOLO_DIR / "ir" / "val" / "labels"

# Output directories
OUT_DAY_RGB = BASE_DIR / "val_day_full"
OUT_NIGHT_RGB = BASE_DIR / "val_night_full"
OUT_DAY_IR = BASE_DIR / "val_day_ir_full"
OUT_NIGHT_IR = BASE_DIR / "val_night_ir_full"

# Number of images to sample per sequence for brightness computation
BRIGHTNESS_SAMPLE_SIZE = 10

YAML_TEMPLATE = """\
# {title}
path: {path}
train: images
val: images

nc: 7
names:
  0: ship
  1: car
  2: cyclist
  3: pedestrian
  4: bus
  5: drone
  6: plane
"""


# =============================================================================
# HELPERS
# =============================================================================

def get_video_id(filename):
    """'DJI_0022_1_00000.jpg' -> 'DJI_0022'"""
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return stem


def collect_video_ids(images_dir):
    """Return set of video IDs found in a directory of images."""
    video_ids = set()
    if not images_dir.exists():
        print(f"  WARNING: {images_dir} does not exist.")
        return video_ids
    for img in images_dir.glob("*.jpg"):
        video_ids.add(get_video_id(img.name))
    return video_ids


def group_images_by_video(images_dir):
    """
    Return dict: {video_id: [sorted list of image paths]}.
    """
    groups = {}
    for img in sorted(images_dir.glob("*.jpg")):
        vid = get_video_id(img.name)
        groups.setdefault(vid, []).append(img)
    return groups


def mean_brightness(image_paths, sample_size):
    """
    Compute mean grayscale pixel value (0-255) for a list of images.
    Samples up to sample_size evenly-spaced images.
    """
    if len(image_paths) == 0:
        return 0.0
    step = max(1, len(image_paths) // sample_size)
    sampled = image_paths[::step][:sample_size]
    values = []
    for p in sampled:
        try:
            img = Image.open(p).convert("L")  # grayscale
            values.append(np.mean(np.array(img)))
        except Exception:
            pass
    return float(np.mean(values)) if values else 0.0


def build_filename_sets(images_by_video, day_video_ids, night_video_ids):
    """
    Split filenames into day/night sets.
    """
    day_names = set()
    night_names = set()
    for vid, paths in images_by_video.items():
        if vid in day_video_ids:
            day_names.update(p.name for p in paths)
        elif vid in night_video_ids:
            night_names.update(p.name for p in paths)
    return day_names, night_names


def copy_by_filenames(images_src, labels_src, out_dir, filenames, label):
    """
    Copy a specific set of files from images_src/labels_src into out_dir.
    Clears out_dir first to avoid stale files.
    Returns count of images copied.
    """
    img_out = out_dir / "images"
    lbl_out = out_dir / "labels"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    img_out.mkdir(parents=True)
    lbl_out.mkdir(parents=True)

    copied = 0
    missing = 0

    for fname in sorted(filenames):
        img_src = images_src / fname
        lbl_src = labels_src / Path(fname).with_suffix(".txt").name

        if not img_src.exists():
            missing += 1
            continue

        shutil.copy2(img_src, img_out / fname)

        if lbl_src.exists():
            shutil.copy2(lbl_src, lbl_out / lbl_src.name)
        else:
            (lbl_out / lbl_src.name).touch()

        copied += 1

    status = f"{copied} images"
    if missing:
        status += f", {missing} missing from source (skipped)"
    print(f"  {label}: {status}")
    return copied


def create_yaml(out_dir, title):
    """Create dataset YAML config pointing to out_dir."""
    yaml_path = BASE_DIR / f"{out_dir.name}_dataset.yaml"
    content = YAML_TEMPLATE.format(title=title, path=out_dir.as_posix())
    with open(yaml_path, "w") as f:
        f.write(content)
    print(f"  Created YAML: {yaml_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 65)
    print("Create Full Day/Night Validation Splits")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Step 1: Determine day/night video IDs from seed directories
    # ------------------------------------------------------------------
    print("\n[1/5] Reading seed day/night subsets to determine video IDs...")

    day_video_ids = collect_video_ids(SEED_DAY_RGB)
    night_video_ids = collect_video_ids(SEED_NIGHT_RGB)

    overlap = day_video_ids & night_video_ids
    if overlap:
        print(f"  WARNING: {len(overlap)} video ID(s) in both seeds: {overlap}")
        print("  Excluding these.")
        day_video_ids -= overlap
        night_video_ids -= overlap

    print(f"  Day video IDs   ({len(day_video_ids)}): {sorted(day_video_ids)}")
    print(f"  Night video IDs ({len(night_video_ids)}): {sorted(night_video_ids)}")

    # ------------------------------------------------------------------
    # Step 2: Group all RGB val images by video ID
    # ------------------------------------------------------------------
    print("\n[2/5] Grouping RGB val images by video ID...")

    images_by_video = group_images_by_video(FULL_RGB_IMAGES)
    all_val_video_ids = set(images_by_video.keys())
    unknown_video_ids = all_val_video_ids - day_video_ids - night_video_ids

    known_day_in_val = day_video_ids & all_val_video_ids
    known_night_in_val = night_video_ids & all_val_video_ids

    print(f"  Total video IDs in full val set: {len(all_val_video_ids)}")
    print(f"  Known day in val:   {sorted(known_day_in_val)}")
    print(f"  Known night in val: {sorted(known_night_in_val)}")
    print(f"  Unknown ({len(unknown_video_ids)}): {sorted(unknown_video_ids)}")

    # ------------------------------------------------------------------
    # Step 3: Brightness-based auto-classification of unknown sequences
    # ------------------------------------------------------------------
    print(f"\n[3/5] Computing brightness for all {len(all_val_video_ids)} sequences"
          f" (sampling up to {BRIGHTNESS_SAMPLE_SIZE} images each)...")

    brightness = {}
    for vid in sorted(all_val_video_ids):
        brightness[vid] = mean_brightness(images_by_video[vid], BRIGHTNESS_SAMPLE_SIZE)

    # Calibrate threshold from known examples
    ref_day_brightness = [brightness[v] for v in known_day_in_val if v in brightness]
    ref_night_brightness = [brightness[v] for v in known_night_in_val if v in brightness]

    if ref_day_brightness and ref_night_brightness:
        mean_day = np.mean(ref_day_brightness)
        mean_night = np.mean(ref_night_brightness)
        threshold = (mean_day + mean_night) / 2.0
        print(f"\n  Reference brightness:")
        print(f"    Day   sequences: mean={mean_day:.1f}  ({', '.join(f'{v}={brightness[v]:.1f}' for v in sorted(known_day_in_val))})")
        print(f"    Night sequences: mean={mean_night:.1f}  ({', '.join(f'{v}={brightness[v]:.1f}' for v in sorted(known_night_in_val))})")
        print(f"    Auto-classification threshold: {threshold:.1f}")
    else:
        threshold = 80.0
        print(f"  WARNING: No known day or night sequences in val set for calibration.")
        print(f"  Using fixed threshold: {threshold:.1f}")

    # Auto-classify unknowns
    auto_day = set()
    auto_night = set()
    print(f"\n  Auto-classification results for {len(unknown_video_ids)} unknown sequences:")
    print(f"  {'Video ID':<15} {'Brightness':>10}  {'Class':>5}")
    print(f"  {'-'*15} {'-'*10}  {'-'*5}")
    for vid in sorted(unknown_video_ids):
        b = brightness[vid]
        label = "day" if b >= threshold else "night"
        if b >= threshold:
            auto_day.add(vid)
        else:
            auto_night.add(vid)
        marker = ""
        if abs(b - threshold) < 15:
            marker = " (?)"
        print(f"  {vid:<15} {b:>10.1f}  {label:>5}{marker}")

    # Merge auto-classified with known
    final_day_ids = day_video_ids | auto_day
    final_night_ids = night_video_ids | auto_night

    print(f"\n  Final day video IDs   ({len(final_day_ids & all_val_video_ids)}): "
          f"{sorted(final_day_ids & all_val_video_ids)}")
    print(f"  Final night video IDs ({len(final_night_ids & all_val_video_ids)}): "
          f"{sorted(final_night_ids & all_val_video_ids)}")

    # ------------------------------------------------------------------
    # Step 4: Build filename sets and copy images + labels
    # ------------------------------------------------------------------
    print("\n[4/5] Copying images and labels...")

    day_names, night_names = build_filename_sets(
        images_by_video, final_day_ids, final_night_ids
    )

    # Report sequences included
    day_seqs = sorted({get_video_id(f) + "_" + f.split("_")[2] for f in day_names})
    night_seqs = sorted({get_video_id(f) + "_" + f.split("_")[2] for f in night_names})
    print(f"  Day sequences   ({len(day_seqs)}): {day_seqs}")
    print(f"  Night sequences ({len(night_seqs)}): {night_seqs}")
    print()

    rgb_day_count = copy_by_filenames(
        FULL_RGB_IMAGES, FULL_RGB_LABELS, OUT_DAY_RGB, day_names, "RGB day"
    )
    rgb_night_count = copy_by_filenames(
        FULL_RGB_IMAGES, FULL_RGB_LABELS, OUT_NIGHT_RGB, night_names, "RGB night"
    )
    ir_day_count = copy_by_filenames(
        FULL_IR_IMAGES, FULL_IR_LABELS, OUT_DAY_IR, day_names, "IR day"
    )
    ir_night_count = copy_by_filenames(
        FULL_IR_IMAGES, FULL_IR_LABELS, OUT_NIGHT_IR, night_names, "IR night"
    )

    # ------------------------------------------------------------------
    # Step 5: Create YAML configs
    # ------------------------------------------------------------------
    print("\n[5/5] Creating YAML dataset configs...")

    create_yaml(OUT_DAY_RGB,   "Day-only full RGB validation set")
    create_yaml(OUT_NIGHT_RGB, "Night-only full RGB validation set")
    create_yaml(OUT_DAY_IR,    "Day-only full IR validation set")
    create_yaml(OUT_NIGHT_IR,  "Night-only full IR validation set")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("DONE")
    print("=" * 65)
    print(f"  val_day_full      (RGB): {rgb_day_count} images")
    print(f"  val_night_full    (RGB): {rgb_night_count} images")
    print(f"  val_day_ir_full    (IR): {ir_day_count} images")
    print(f"  val_night_ir_full  (IR): {ir_night_count} images")
    if rgb_day_count != ir_day_count or rgb_night_count != ir_night_count:
        print()
        print("  WARNING: RGB and IR image counts differ - some IR source files are missing.")
    print()
    print("NOTE: Review the auto-classification above. If any sequences are")
    print("      misclassified (marked with '?'), manually add them to")
    print("      day_video_ids or night_video_ids in the seed directories.")
    print()
    print("Evaluate with:")
    print("  python baselines/evaluate_yolov8.py \\")
    print("      --model runs/yolov8n_rgb_scratch_v2/weights/best.pt \\")
    print("      --modality val_day_full")
    print("  python baselines/evaluate_yolov8.py \\")
    print("      --model runs/yolov8n_rgb_scratch_v2/weights/best.pt \\")
    print("      --modality val_night_full")
    print("  python baselines/evaluate_yolov8.py \\")
    print("      --model runs/yolov8n_ir_scratch/weights/best.pt \\")
    print("      --modality val_day_ir_full")
    print("  python baselines/evaluate_yolov8.py \\")
    print("      --model runs/yolov8n_ir_scratch/weights/best.pt \\")
    print("      --modality val_night_ir_full")


if __name__ == "__main__":
    main()
