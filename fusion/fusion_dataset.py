"""
RGB+IR Fusion Dataset for YOLOv8 Training
==========================================
Custom dataset that loads paired RGB and IR images by matching filenames,
concatenates them into 4-channel tensors, and provides YOLO-format labels.
"""

import cv2
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
import torch


class RGBTFusionDataset(Dataset):
    """
    Dataset for loading paired RGB+IR images for early fusion.

    Expects:
        - RGB images in: {rgb_root}/{split}/images/*.jpg
        - IR images in:  {ir_root}/{split}/images/*.jpg  (same filenames)
        - Labels in:     {rgb_root}/{split}/labels/*.txt (YOLO format)

    Returns:
        - image: torch.Tensor of shape (4, H, W) - RGB(3) + IR(1)
        - labels: YOLO format bounding boxes
    """

    def __init__(self, rgb_root, ir_root, split="train", img_size=640, augment=False):
        """
        Args:
            rgb_root: Path to RGB dataset root (containing train/val folders)
            ir_root: Path to IR dataset root
            split: "train" or "val"
            img_size: Target image size (images will be resized)
            augment: Whether to apply augmentations (handled by trainer)
        """
        self.rgb_root = Path(rgb_root)
        self.ir_root = Path(ir_root)
        self.split = split
        self.img_size = img_size
        self.augment = augment

        # Build paths
        self.rgb_image_dir = self.rgb_root / split / "images"
        self.ir_image_dir = self.ir_root / split / "images"
        self.label_dir = self.rgb_root / split / "labels"

        # Get list of RGB images (defines the dataset)
        self.image_files = sorted(list(self.rgb_image_dir.glob("*.jpg")))

        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.rgb_image_dir}")

        # Verify IR images exist
        self._verify_pairs()

        print(f"[FusionDataset] Loaded {len(self.image_files)} RGB+IR pairs for {split}")

    def _verify_pairs(self):
        """Verify that each RGB image has a matching IR image."""
        missing = []
        for rgb_path in self.image_files[:100]:  # Check first 100
            ir_path = self.ir_image_dir / rgb_path.name
            if not ir_path.exists():
                missing.append(rgb_path.name)

        if missing:
            print(f"[FusionDataset] WARNING: {len(missing)} IR images missing")
            for name in missing[:5]:
                print(f"  - {name}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Get file paths
        rgb_path = self.image_files[idx]
        ir_path = self.ir_image_dir / rgb_path.name
        label_path = self.label_dir / rgb_path.name.replace(".jpg", ".txt")

        # Load RGB image (BGR -> RGB)
        rgb_img = cv2.imread(str(rgb_path))
        if rgb_img is None:
            raise ValueError(f"Failed to load RGB image: {rgb_path}")
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

        # Load IR image as grayscale
        ir_img = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        if ir_img is None:
            # Fallback: create zero IR channel
            ir_img = np.zeros((rgb_img.shape[0], rgb_img.shape[1]), dtype=np.uint8)

        # Store original shape for label scaling
        orig_h, orig_w = rgb_img.shape[:2]

        # Resize to target size (letterbox would be better but keeping simple)
        rgb_img = cv2.resize(rgb_img, (self.img_size, self.img_size))
        ir_img = cv2.resize(ir_img, (self.img_size, self.img_size))

        # Stack into 4-channel: [R, G, B, IR]
        ir_expanded = np.expand_dims(ir_img, axis=-1)  # (H, W, 1)
        fused_img = np.concatenate([rgb_img, ir_expanded], axis=-1)  # (H, W, 4)

        # Normalize to [0, 1] and convert to CHW
        fused_img = fused_img.astype(np.float32) / 255.0
        fused_img = np.transpose(fused_img, (2, 0, 1))  # (4, H, W)
        fused_tensor = torch.from_numpy(fused_img)

        # Load labels
        labels = self._load_labels(label_path)

        return {
            "img": fused_tensor,
            "cls": labels[:, 0:1] if len(labels) > 0 else torch.zeros((0, 1)),
            "bboxes": labels[:, 1:5] if len(labels) > 0 else torch.zeros((0, 4)),
            "batch_idx": torch.zeros(len(labels)),  # Will be set in collate
            "img_path": str(rgb_path),
            "ori_shape": (orig_h, orig_w),
            "resized_shape": (self.img_size, self.img_size),
        }

    def _load_labels(self, label_path):
        """Load YOLO format labels: class x_center y_center width height"""
        if not label_path.exists():
            return torch.zeros((0, 5), dtype=torch.float32)

        labels = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = float(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    labels.append([cls_id, x_center, y_center, width, height])

        if labels:
            return torch.tensor(labels, dtype=torch.float32)
        return torch.zeros((0, 5), dtype=torch.float32)


def collate_fn(batch):
    """
    Custom collate function for batching fusion data.
    Formats data for YOLO training.
    """
    # Stack images
    imgs = torch.stack([item["img"] for item in batch])

    # Collect labels with batch indices
    batch_idx_list = []
    cls_list = []
    bboxes_list = []

    for i, item in enumerate(batch):
        n = len(item["cls"])
        if n > 0:
            batch_idx_list.append(torch.full((n,), i, dtype=torch.float32))
            cls_list.append(item["cls"].squeeze(-1))
            bboxes_list.append(item["bboxes"])

    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list)
        cls = torch.cat(cls_list)
        bboxes = torch.cat(bboxes_list)
    else:
        batch_idx = torch.zeros(0)
        cls = torch.zeros(0)
        bboxes = torch.zeros((0, 4))

    return {
        "img": imgs,
        "batch_idx": batch_idx,
        "cls": cls,
        "bboxes": bboxes,
        "img_path": [item["img_path"] for item in batch],
        "ori_shape": [item["ori_shape"] for item in batch],
        "resized_shape": [item["resized_shape"] for item in batch],
    }


# Test function
if __name__ == "__main__":
    # Test the dataset
    BASE_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets\RGBT-Tiny_YOLO_rgb_ir")

    dataset = RGBTFusionDataset(
        rgb_root=BASE_DIR / "rgb",
        ir_root=BASE_DIR / "ir",
        split="train",
        img_size=640
    )

    print(f"\nDataset size: {len(dataset)}")

    # Test single item
    sample = dataset[0]
    print(f"Image shape: {sample['img'].shape}")
    print(f"Classes: {sample['cls'].shape}")
    print(f"Bboxes: {sample['bboxes'].shape}")
    print(f"Image path: {sample['img_path']}")

    # Test dataloader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(loader))
    print(f"\nBatch img shape: {batch['img'].shape}")
    print(f"Batch idx: {batch['batch_idx'].shape}")
    print(f"Batch cls: {batch['cls'].shape}")
    print(f"Batch bboxes: {batch['bboxes'].shape}")
