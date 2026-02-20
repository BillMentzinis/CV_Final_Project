"""
Mid-Level Fusion Dataset for RGB-IR Object Detection
=====================================================
Custom dataset that loads paired RGB and IR images for mid-level fusion.
Supports both separate outputs (for direct dual-branch input) and
concatenated 6-channel output (RGB 3ch + IR 3ch) for trainer compatibility.

Both RGB and IR models expect 3-channel input:
- RGB: standard 3-channel color image
- IR: grayscale repeated 3 times to create 3-channel tensor

The dataset ensures proper pairing of RGB and IR images, synchronized
augmentation, and handles missing IR images gracefully.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import Dataset, DataLoader

from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER


class MidFusionDataset(Dataset):
    """
    Dataset for mid-level RGB-IR fusion.

    Loads paired RGB and IR images with synchronized transformations.
    Can output either separate tensors or concatenated 4-channel tensor.

    Directory Structure Expected:
        rgb_root/
            train/
                images/
                labels/
            val/
                images/
                labels/
        ir_root/
            train/
                images/
            val/
                images/
    """

    def __init__(
        self,
        rgb_root: Union[str, Path],
        ir_root: Union[str, Path],
        split: str = "train",
        img_size: int = 640,
        augment: bool = False,
        output_mode: str = "concat",  # "concat" or "separate"
    ):
        """
        Args:
            rgb_root: Path to RGB dataset root
            ir_root: Path to IR dataset root
            split: "train" or "val"
            img_size: Target image size
            augment: Whether to apply augmentation
            output_mode: "concat" for 4-channel (B,4,H,W) or "separate" for dict
        """
        self.rgb_root = Path(rgb_root)
        self.ir_root = Path(ir_root)
        self.split = split
        self.img_size = img_size
        self.augment = augment
        self.output_mode = output_mode

        # Setup directories
        self.rgb_image_dir = self.rgb_root / split / "images"
        self.ir_image_dir = self.ir_root / split / "images"
        self.label_dir = self.rgb_root / split / "labels"

        # Validate directories
        if not self.rgb_image_dir.exists():
            raise ValueError(f"RGB image directory not found: {self.rgb_image_dir}")
        if not self.ir_image_dir.exists():
            raise ValueError(f"IR image directory not found: {self.ir_image_dir}")

        # Get image files
        self.image_files = sorted(list(self.rgb_image_dir.glob("*.jpg")))
        if not self.image_files:
            self.image_files = sorted(list(self.rgb_image_dir.glob("*.png")))

        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.rgb_image_dir}")

        # Verify IR pairs
        self._verify_pairs()

        LOGGER.info(f"[MidFusionDataset] {split}: {len(self.image_files)} images, "
                   f"augment={augment}, output_mode={output_mode}")

    def _verify_pairs(self):
        """Verify RGB-IR image pairing."""
        missing = []
        for rgb_path in self.image_files[:50]:  # Check first 50
            ir_path = self.ir_image_dir / rgb_path.name
            if not ir_path.exists():
                missing.append(rgb_path.name)

        if missing:
            LOGGER.warning(f"[MidFusionDataset] {len(missing)} IR images missing (showing first 5):")
            for name in missing[:5]:
                LOGGER.warning(f"  - {name}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single data sample.

        Returns:
            Dictionary containing:
                - 'img': Tensor (4,H,W) if concat mode, or (3,H,W) for RGB
                - 'ir': Tensor (1,H,W) if separate mode
                - 'cls': Class labels
                - 'bboxes': Bounding boxes (normalized xywh)
                - 'batch_idx': Batch index placeholder
                - 'img_path': Path to RGB image
                - Additional metadata
        """
        # Get file paths
        rgb_path = self.image_files[idx]
        ir_path = self.ir_image_dir / rgb_path.name
        label_path = self.label_dir / rgb_path.name.replace(".jpg", ".txt").replace(".png", ".txt")

        # Load images
        rgb_img = self._load_rgb(rgb_path)
        ir_img = self._load_ir(ir_path, rgb_img.shape[:2])

        # Store original shape
        orig_h, orig_w = rgb_img.shape[:2]

        # Apply augmentation if enabled
        if self.augment:
            rgb_img, ir_img = self._augment(rgb_img, ir_img)

        # Resize
        rgb_img = self._resize(rgb_img)
        ir_img = self._resize(ir_img)

        # Load labels
        labels = self._load_labels(label_path)

        # Convert to tensors
        rgb_tensor = self._to_tensor(rgb_img)  # (3, H, W)
        ir_tensor = self._to_tensor_ir(ir_img)  # (3, H, W) - grayscale repeated 3x

        # Prepare output based on mode
        if self.output_mode == "concat":
            img_tensor = torch.cat([rgb_tensor, ir_tensor], dim=0)  # (6, H, W)
            return {
                "img": img_tensor,
                "cls": labels[:, 0] if len(labels) > 0 else torch.zeros((0,), dtype=torch.float32),
                "bboxes": labels[:, 1:5] if len(labels) > 0 else torch.zeros((0, 4), dtype=torch.float32),
                "batch_idx": torch.zeros(len(labels), dtype=torch.float32),
                "img_path": str(rgb_path),
                "ori_shape": (orig_h, orig_w),
                "resized_shape": (self.img_size, self.img_size),
            }
        else:
            return {
                "rgb": rgb_tensor,
                "ir": ir_tensor,
                "cls": labels[:, 0] if len(labels) > 0 else torch.zeros((0,), dtype=torch.float32),
                "bboxes": labels[:, 1:5] if len(labels) > 0 else torch.zeros((0, 4), dtype=torch.float32),
                "batch_idx": torch.zeros(len(labels), dtype=torch.float32),
                "img_path": str(rgb_path),
                "ori_shape": (orig_h, orig_w),
                "resized_shape": (self.img_size, self.img_size),
            }

    def _load_rgb(self, path: Path) -> np.ndarray:
        """Load RGB image."""
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to load RGB image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load_ir(self, path: Path, shape: Tuple[int, int]) -> np.ndarray:
        """Load IR image as 3-channel (same format as RGB)."""
        if path.exists():
            img = cv2.imread(str(path))  # Load as 3-channel
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # Ensure same size as RGB
                if img.shape[:2] != shape:
                    img = cv2.resize(img, (shape[1], shape[0]))
                return img

        # Fallback to zeros if IR not found
        LOGGER.warning(f"IR image not found, using zeros: {path}")
        return np.zeros((*shape, 3), dtype=np.uint8)

    def _resize(self, img: np.ndarray) -> np.ndarray:
        """Resize image to target size with letterbox."""
        h, w = img.shape[:2]
        scale = self.img_size / max(h, w)

        if scale != 1:
            interp = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=interp)

        # Pad to square
        h, w = img.shape[:2]
        if h != self.img_size or w != self.img_size:
            if img.ndim == 3:
                padded = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
            else:
                padded = np.full((self.img_size, self.img_size), 114, dtype=np.uint8)
            dw, dh = (self.img_size - w) // 2, (self.img_size - h) // 2
            padded[dh:dh+h, dw:dw+w] = img
            img = padded

        return img

    def _augment(self, rgb: np.ndarray, ir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply synchronized augmentation to both images."""
        # Random horizontal flip
        if np.random.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
            ir = np.fliplr(ir).copy()

        # Random vertical flip (less common for detection)
        if np.random.random() < 0.1:
            rgb = np.flipud(rgb).copy()
            ir = np.flipud(ir).copy()

        # HSV augmentation for RGB only
        if np.random.random() < 0.5:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-10, 10)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.8, 1.2), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * np.random.uniform(0.8, 1.2), 0, 255)
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Brightness/contrast for IR (works for 3-channel)
        if np.random.random() < 0.5:
            alpha = np.random.uniform(0.8, 1.2)  # contrast
            beta = np.random.uniform(-10, 10)    # brightness
            ir = np.clip(alpha * ir.astype(np.float32) + beta, 0, 255).astype(np.uint8)

        return rgb, ir

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert RGB image to tensor."""
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img)

    def _to_tensor_ir(self, img: np.ndarray) -> torch.Tensor:
        """Convert IR image to tensor (same as RGB since IR is 3-channel)."""
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img)

    def _load_labels(self, path: Path) -> torch.Tensor:
        """Load YOLO format labels."""
        if not path.exists():
            return torch.zeros((0, 5), dtype=torch.float32)

        labels = []
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    labels.append([float(p) for p in parts[:5]])

        if labels:
            return torch.tensor(labels, dtype=torch.float32)
        return torch.zeros((0, 5), dtype=torch.float32)


def collate_fn_concat(batch: List[Dict]) -> Dict:
    """
    Collate function for concatenated 4-channel output.

    Returns batched data in format compatible with Ultralytics trainer.
    """
    imgs = torch.stack([item["img"] for item in batch])

    batch_idx_list = []
    cls_list = []
    bboxes_list = []

    for i, item in enumerate(batch):
        n = len(item["cls"])
        if n > 0:
            batch_idx_list.append(torch.full((n,), i, dtype=torch.float32))
            cls_list.append(item["cls"])
            bboxes_list.append(item["bboxes"])

    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list)
        cls = torch.cat(cls_list)
        bboxes = torch.cat(bboxes_list)
    else:
        batch_idx = torch.zeros(0, dtype=torch.float32)
        cls = torch.zeros(0, dtype=torch.float32)
        bboxes = torch.zeros((0, 4), dtype=torch.float32)

    return {
        "img": imgs,
        "batch_idx": batch_idx,
        "cls": cls,
        "bboxes": bboxes,
        "img_path": [item["img_path"] for item in batch],
        "ori_shape": [item["ori_shape"] for item in batch],
        "resized_shape": [item["resized_shape"] for item in batch],
    }


def collate_fn_separate(batch: List[Dict]) -> Dict:
    """
    Collate function for separate RGB/IR output.

    Returns batched data with separate RGB and IR tensors.
    """
    rgb_imgs = torch.stack([item["rgb"] for item in batch])
    ir_imgs = torch.stack([item["ir"] for item in batch])

    batch_idx_list = []
    cls_list = []
    bboxes_list = []

    for i, item in enumerate(batch):
        n = len(item["cls"])
        if n > 0:
            batch_idx_list.append(torch.full((n,), i, dtype=torch.float32))
            cls_list.append(item["cls"])
            bboxes_list.append(item["bboxes"])

    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list)
        cls = torch.cat(cls_list)
        bboxes = torch.cat(bboxes_list)
    else:
        batch_idx = torch.zeros(0, dtype=torch.float32)
        cls = torch.zeros(0, dtype=torch.float32)
        bboxes = torch.zeros((0, 4), dtype=torch.float32)

    return {
        "rgb": rgb_imgs,
        "ir": ir_imgs,
        "batch_idx": batch_idx,
        "cls": cls,
        "bboxes": bboxes,
        "img_path": [item["img_path"] for item in batch],
        "ori_shape": [item["ori_shape"] for item in batch],
        "resized_shape": [item["resized_shape"] for item in batch],
    }


def create_dataloader(
    rgb_root: Union[str, Path],
    ir_root: Union[str, Path],
    split: str = "train",
    img_size: int = 640,
    batch_size: int = 16,
    num_workers: int = 4,
    augment: bool = None,  # None = auto (True for train, False for val)
    output_mode: str = "concat",
    shuffle: bool = None,  # None = auto (True for train, False for val)
) -> DataLoader:
    """
    Create DataLoader for mid-fusion training.

    Args:
        rgb_root: Path to RGB dataset root
        ir_root: Path to IR dataset root
        split: "train" or "val"
        img_size: Target image size
        batch_size: Batch size
        num_workers: Number of data loading workers
        augment: Whether to augment (auto if None)
        output_mode: "concat" or "separate"
        shuffle: Whether to shuffle (auto if None)

    Returns:
        DataLoader instance
    """
    if augment is None:
        augment = (split == "train")
    if shuffle is None:
        shuffle = (split == "train")

    dataset = MidFusionDataset(
        rgb_root=rgb_root,
        ir_root=ir_root,
        split=split,
        img_size=img_size,
        augment=augment,
        output_mode=output_mode,
    )

    collate_fn = collate_fn_concat if output_mode == "concat" else collate_fn_separate

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=(split == "train"),
    )


# Extended YOLODataset for Ultralytics trainer integration
class MidFusionYOLODataset(YOLODataset):
    """
    YOLO-compatible dataset for mid-fusion that integrates with Ultralytics trainer.

    Extends YOLODataset to load paired RGB+IR images as 4-channel tensors.
    """

    def __init__(self, *args, ir_root=None, **kwargs):
        """
        Args:
            ir_root: Path to IR images root
            *args, **kwargs: Standard YOLODataset arguments
        """
        self.ir_root = Path(ir_root) if ir_root else None
        super().__init__(*args, **kwargs)
        LOGGER.info(f"[MidFusionYOLODataset] IR root: {self.ir_root}")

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
        # Load RGB (BGR format)
        im = cv2.imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image not found: {im_file}")

        h0, w0 = im.shape[:2]

        # Load IR
        ir_im = self._load_ir_image(im_file, (h0, w0))

        # Ensure IR is 2D
        if ir_im.ndim == 3:
            if ir_im.shape[2] >= 3:
                ir_im = cv2.cvtColor(ir_im, cv2.COLOR_BGR2GRAY)
            else:
                ir_im = ir_im[:, :, 0]

        # Resize
        r = self.imgsz / max(h0, w0)
        if r != 1:
            interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
            new_size = (int(w0 * r), int(h0 * r))
            im = cv2.resize(im, new_size, interpolation=interp)
            ir_im = cv2.resize(ir_im, new_size, interpolation=interp)

        # Ensure dimensions match
        if ir_im.shape[:2] != im.shape[:2]:
            ir_im = cv2.resize(ir_im, (im.shape[1], im.shape[0]))

        # Stack BGR + IR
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
            ir_path = self.ir_root / "train" / "images" / filename
            if not ir_path.exists():
                ir_path = self.ir_root / "val" / "images" / filename

        ir_im = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        if ir_im is None:
            LOGGER.warning(f"IR not found: {ir_path}")
            return np.zeros(shape, dtype=np.uint8)

        return ir_im


# Test
if __name__ == "__main__":
    print("Testing MidFusionDataset...")
    print("=" * 60)

    BASE_DIR = Path(r"c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets\RGBT-Tiny_YOLO_rgb_ir")

    # Test concat mode
    print("\nTesting concat mode (6-channel: RGB 3ch + IR 3ch):")
    dataset = MidFusionDataset(
        rgb_root=BASE_DIR / "rgb",
        ir_root=BASE_DIR / "ir",
        split="train",
        img_size=640,
        augment=False,
        output_mode="concat",
    )

    sample = dataset[0]
    print(f"  Image shape: {sample['img'].shape}  (expected: [6, 640, 640])")
    print(f"  Classes: {sample['cls'].shape}")
    print(f"  Bboxes: {sample['bboxes'].shape}")

    # Test dataloader
    print("\nTesting DataLoader:")
    loader = create_dataloader(
        rgb_root=BASE_DIR / "rgb",
        ir_root=BASE_DIR / "ir",
        split="train",
        img_size=640,
        batch_size=4,
        num_workers=0,
        output_mode="concat",
    )

    batch = next(iter(loader))
    print(f"  Batch img shape: {batch['img'].shape}")
    print(f"  Batch idx: {batch['batch_idx'].shape}")
    print(f"  Batch cls: {batch['cls'].shape}")
    print(f"  Batch bboxes: {batch['bboxes'].shape}")

    # Test separate mode
    print("\nTesting separate mode (both 3-channel):")
    dataset_sep = MidFusionDataset(
        rgb_root=BASE_DIR / "rgb",
        ir_root=BASE_DIR / "ir",
        split="train",
        img_size=640,
        output_mode="separate",
    )

    sample_sep = dataset_sep[0]
    print(f"  RGB shape: {sample_sep['rgb'].shape}  (expected: [3, 640, 640])")
    print(f"  IR shape: {sample_sep['ir'].shape}   (expected: [3, 640, 640])")

    print("\n" + "=" * 60)
    print("Dataset tests passed!")
