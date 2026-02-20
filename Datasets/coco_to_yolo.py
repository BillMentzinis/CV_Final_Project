"""
COCO to YOLO Format Converter for RGBT-Tiny Dataset

This script:
1. Converts COCO JSON annotations to YOLO .txt format
2. Copies images and labels into YOLOv8 folder structure (train/val)
3. Creates SEPARATE datasets for RGB (channel 00) and IR (channel 01)
4. Uses data_split files to determine train/val assignment

Output structure:
    RGBT-Tiny_YOLO/
    ├── rgb/
    │   ├── train/images, labels
    │   └── val/images, labels
    ├── ir/
    │   ├── train/images, labels
    │   └── val/images, labels
    ├── rgb_dataset.yaml
    └── ir_dataset.yaml

Classes (from COCO annotations):
    0: ship
    1: car
    2: cyclist
    3: pedestrian
    4: bus
    5: drone
    6: plane
"""

import json
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


# Configuration
BASE_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets")
RGBT_TINY_DIR = BASE_DIR / "RGBT-Tiny"
YOLO_DIR = BASE_DIR / "RGBT-Tiny_YOLO_rgb_ir"

# Source paths
IMAGES_DIR = RGBT_TINY_DIR / "images"
ANNOTATIONS_DIR = RGBT_TINY_DIR / "annotations_coco"
SPLIT_DIR = RGBT_TINY_DIR / "data_split"

# COCO annotation files - separated by channel
COCO_FILES = {
    "rgb": {
        "train": ANNOTATIONS_DIR / "instances_00_train2017.json",
        "test": ANNOTATIONS_DIR / "instances_00_test2017.json",
    },
    "ir": {
        "train": ANNOTATIONS_DIR / "instances_01_train2017.json",
        "test": ANNOTATIONS_DIR / "instances_01_test2017.json",
    }
}

# Split files by channel
SPLIT_FILES = {
    "rgb": {
        "train": SPLIT_DIR / "00_train.txt",
        "test": SPLIT_DIR / "00_test.txt",
    },
    "ir": {
        "train": SPLIT_DIR / "01_train.txt",
        "test": SPLIT_DIR / "01_test.txt",
    }
}

# Image dimensions (fixed for this dataset)
IMG_WIDTH = 640
IMG_HEIGHT = 512


def load_coco_annotations(json_path):
    """Load COCO format JSON annotations."""
    print(f"  Loading {json_path.name}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def coco_to_yolo_bbox(bbox, img_width, img_height):
    """
    Convert COCO bbox [x, y, width, height] to YOLO format [x_center, y_center, width, height] (normalized).

    COCO: [x_min, y_min, width, height] in pixels
    YOLO: [x_center, y_center, width, height] normalized 0-1
    """
    x_min, y_min, w, h = bbox

    # Calculate center coordinates
    x_center = x_min + w / 2
    y_center = y_min + h / 2

    # Normalize to 0-1
    x_center /= img_width
    y_center /= img_height
    w /= img_width
    h /= img_height

    # Clamp values to [0, 1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    w = max(0, min(1, w))
    h = max(0, min(1, h))

    return x_center, y_center, w, h


def process_coco_file(coco_data):
    """
    Process COCO data and return annotations grouped by image.

    Returns:
        dict: {image_filename: [(class_id, x_center, y_center, width, height), ...]}
        set: all image filenames
    """
    # Build image_id to filename mapping
    image_id_to_info = {}
    for img in coco_data['images']:
        image_id_to_info[img['id']] = {
            'file_name': img['file_name'],
            'width': img.get('width', IMG_WIDTH),
            'height': img.get('height', IMG_HEIGHT)
        }

    # Group annotations by image
    annotations_by_image = defaultdict(list)

    for ann in coco_data['annotations']:
        if ann.get('iscrowd', 0) or ann.get('ignore', 0):
            continue

        image_id = ann['image_id']
        if image_id not in image_id_to_info:
            continue

        img_info = image_id_to_info[image_id]
        file_name = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']

        # Convert bbox
        bbox = ann['bbox']
        x_center, y_center, w, h = coco_to_yolo_bbox(bbox, img_width, img_height)

        # Skip invalid boxes
        if w <= 0 or h <= 0:
            continue

        class_id = ann['category_id']
        annotations_by_image[file_name].append((class_id, x_center, y_center, w, h))

    all_images = set(image_id_to_info[img_id]['file_name'] for img_id in image_id_to_info)
    return annotations_by_image, all_images


def write_yolo_label(label_path, annotations):
    """Write YOLO format label file."""
    label_path.parent.mkdir(parents=True, exist_ok=True)

    with open(label_path, 'w') as f:
        for class_id, x_center, y_center, w, h in annotations:
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")


def copy_image(src_path, dst_path):
    """Copy image file to destination."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.exists():
        shutil.copy2(src_path, dst_path)
        return True
    return False


def create_yolo_structure():
    """Create YOLO directory structure for both RGB and IR."""
    for modality in ['rgb', 'ir']:
        for split in ['train', 'val']:
            for subdir in ['images', 'labels']:
                path = YOLO_DIR / modality / split / subdir
                path.mkdir(parents=True, exist_ok=True)
    print(f"Created directory structure in {YOLO_DIR}")


def get_unique_filename(file_name):
    """
    Convert path like 'DJI_0022_1/00/00000.jpg' to unique filename 'DJI_0022_1_00000.jpg'
    Removes the channel folder (00 or 01) since we're separating by modality folder.
    """
    parts = file_name.replace('\\', '/').split('/')
    # parts = ['DJI_0022_1', '00', '00000.jpg']
    # We want: 'DJI_0022_1_00000.jpg'
    if len(parts) == 3:
        return f"{parts[0]}_{parts[2]}"
    return file_name.replace('/', '_').replace('\\', '_')


def load_split_files(modality):
    """Load train and test split files for a modality."""
    train_files = set()
    val_files = set()

    train_split_file = SPLIT_FILES[modality]["train"]
    test_split_file = SPLIT_FILES[modality]["test"]

    if train_split_file.exists():
        with open(train_split_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    train_files.add(line + ".jpg")

    if test_split_file.exists():
        with open(test_split_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    val_files.add(line + ".jpg")

    return train_files, val_files


def process_modality(modality, modality_name):
    """Process a single modality (RGB or IR)."""
    print(f"\n{'='*60}")
    print(f"Processing {modality_name.upper()} images (channel {'00' if modality == 'rgb' else '01'})")
    print(f"{'='*60}")

    # Load annotations
    print("\nLoading COCO annotations...")
    all_annotations = {}
    all_images = set()

    for split_type, json_path in COCO_FILES[modality].items():
        if not json_path.exists():
            print(f"  Warning: {json_path} not found, skipping...")
            continue

        coco_data = load_coco_annotations(json_path)
        annotations, images = process_coco_file(coco_data)

        # Merge annotations
        for file_name, anns in annotations.items():
            if file_name in all_annotations:
                all_annotations[file_name].extend(anns)
            else:
                all_annotations[file_name] = anns

        all_images.update(images)
        print(f"    {split_type}: {len(images)} images, {sum(len(a) for a in annotations.values())} annotations")

    print(f"  Total: {len(all_images)} images, {sum(len(a) for a in all_annotations.values())} annotations")

    # Load splits
    print("\nLoading data splits...")
    train_files, val_files = load_split_files(modality)
    print(f"  Train: {len(train_files)} images")
    print(f"  Val: {len(val_files)} images")

    # Process images
    print("\nCopying images and creating labels...")
    stats = {
        'train_images': 0,
        'train_labels': 0,
        'val_images': 0,
        'val_labels': 0,
        'skipped': 0
    }

    all_file_names = all_images | train_files | val_files

    for file_name in tqdm(all_file_names, desc=f"{modality_name}"):
        # Determine split
        if file_name in train_files:
            split = 'train'
        elif file_name in val_files:
            split = 'val'
        else:
            stats['skipped'] += 1
            continue

        # Generate unique filename
        unique_name = get_unique_filename(file_name)
        label_name = unique_name.replace('.jpg', '.txt')

        # Source image path
        src_image = IMAGES_DIR / file_name

        # Destination paths (now includes modality subfolder)
        dst_image = YOLO_DIR / modality / split / 'images' / unique_name
        dst_label = YOLO_DIR / modality / split / 'labels' / label_name

        # Copy image
        if copy_image(src_image, dst_image):
            stats[f'{split}_images'] += 1

        # Write label (even if empty - YOLO expects matching label files)
        annotations = all_annotations.get(file_name, [])
        write_yolo_label(dst_label, annotations)
        stats[f'{split}_labels'] += 1

    # Print summary
    print(f"\n{modality_name} Summary:")
    print(f"  Train - Images: {stats['train_images']}, Labels: {stats['train_labels']}")
    print(f"  Val   - Images: {stats['val_images']}, Labels: {stats['val_labels']}")
    if stats['skipped'] > 0:
        print(f"  Skipped: {stats['skipped']}")

    return stats


def create_yaml_config(modality, modality_name):
    """Create dataset.yaml for a modality."""
    yaml_content = f"""# RGBT-Tiny {modality_name} Dataset Configuration for YOLOv8
# Auto-generated by coco_to_yolo.py

path: {YOLO_DIR / modality}
train: train/images
val: val/images

# Classes
names:
  0: ship
  1: car
  2: cyclist
  3: pedestrian
  4: bus
  5: drone
  6: plane

# Number of classes
nc: 7
"""
    yaml_path = YOLO_DIR / f"{modality}_dataset.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"Created: {yaml_path}")
    return yaml_path


def main():
    print("=" * 60)
    print("COCO to YOLO Converter for RGBT-Tiny Dataset")
    print("Separate RGB and IR datasets")
    print("=" * 60)

    # Create output directory structure
    print("\n[1/3] Creating YOLO directory structure...")
    create_yolo_structure()

    # Process each modality
    print("\n[2/3] Processing images and annotations...")

    rgb_stats = process_modality("rgb", "RGB")
    ir_stats = process_modality("ir", "IR")

    # Create YAML configs
    print("\n[3/3] Creating dataset configuration files...")
    create_yaml_config("rgb", "RGB")
    create_yaml_config("ir", "IR")

    # Final summary
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print(f"\nOutput directory: {YOLO_DIR}")
    print(f"\nRGB Dataset:")
    print(f"  Train: {rgb_stats['train_images']} images")
    print(f"  Val:   {rgb_stats['val_images']} images")
    print(f"\nIR Dataset:")
    print(f"  Train: {ir_stats['train_images']} images")
    print(f"  Val:   {ir_stats['val_images']} images")
    print(f"\nYAML configs:")
    print(f"  {YOLO_DIR / 'rgb_dataset.yaml'}")
    print(f"  {YOLO_DIR / 'ir_dataset.yaml'}")


if __name__ == "__main__":
    main()
