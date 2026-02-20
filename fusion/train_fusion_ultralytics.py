"""
RGB+IR Fusion Training with Ultralytics Pipeline
=================================================
Trains 4-channel RGB+IR YOLOv8n using Ultralytics' native training loop
with a custom dataloader for fusion data.

This approach provides:
- Full Ultralytics augmentation pipeline (mosaic, hsv, flips, etc.)
- Proper mAP evaluation during training
- All Ultralytics callbacks and logging
- Custom 4-channel RGB+IR data loading

Usage:
    python train_fusion_ultralytics.py --epochs 250 --batch 16
    python train_fusion_ultralytics.py --yaml yolov8n-fusion.yaml --epochs 100
"""

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import numpy as np
import cv2

from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER
from ultralytics.cfg import DEFAULT_CFG

# Add parent to path for imports
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
PROJECT_ROOT = FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# CONFIGURATION
# =============================================================================

DATASET_DIR = PROJECT_ROOT / "Datasets" / "RGBT-Tiny_YOLO_rgb_ir"
OUTPUT_DIR = PROJECT_ROOT / "runs"
MODEL_YAML = ROOT / "yolov8n-fusion.yaml"
DATA_YAML = ROOT / "fusion_dataset.yaml"

# Class names for RGBT-Tiny
CLASS_NAMES = ['ship', 'car', 'cyclist', 'pedestrian', 'bus', 'drone', 'plane']

# Global IR root (set during training initialization)
_IR_ROOT = None


# =============================================================================
# CHANNEL-AWARE HSV AUGMENTATION
# =============================================================================

class ChannelAwareHSV:
    """HSV augmentation that only touches RGB channels (0:3).
    IR channels (3+) receive brightness-only variation (vgain).
    Replaces Ultralytics RandomHSV for multi-channel fusion inputs."""

    def __init__(self, hgain=0.015, sgain=0.7, vgain=0.4):
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def __call__(self, labels):
        img = labels["img"]  # HWC uint8 numpy
        if img.shape[2] >= 3:
            r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
            hue, sat, val = cv2.split(cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV))
            dtype = img.dtype
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
            hsv_out = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            img[:, :, :3] = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)
        if img.shape[2] > 3:
            v = np.random.uniform(1 - self.vgain, 1 + self.vgain)
            img[:, :, 3:] = np.clip(img[:, :, 3:].astype(np.float32) * v, 0, 255).astype(img.dtype)
        labels["img"] = img
        return labels


# =============================================================================
# CUSTOM FUSION DATASET
# =============================================================================

class RGBTFusionYOLODataset(YOLODataset):
    """
    Custom YOLO dataset that loads paired RGB+IR images and creates 4-channel tensors.
    Inherits from YOLODataset to get all augmentation support.
    """

    def __init__(self, *args, ir_root=None, **kwargs):
        """
        Args:
            ir_root: Path to IR images root directory
            *args, **kwargs: Standard YOLODataset arguments
        """
        # Store IR root before calling super().__init__
        self.ir_root = Path(ir_root) if ir_root else None
        super().__init__(*args, **kwargs)
        LOGGER.info(f"Fusion dataset initialized with IR root: {self.ir_root}")

    def load_image(self, i, rect_mode=True):
        """
        Load RGB and IR images, combine into 4-channel.
        Override of YOLODataset.load_image()
        """
        im = self.ims[i]
        if im is None:
            # Load fused image
            im_file = self.im_files[i]
            im, hw_orig, hw_resized = self._load_fused_image(im_file, rect_mode)

            # Store in cache arrays
            self.ims[i] = im
            self.im_hw0[i] = hw_orig
            self.im_hw[i] = hw_resized

            # Manage buffer for mosaic augmentation (critical!)
            if self.augment:
                self.buffer.append(i)
                if len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def _load_fused_image(self, im_file, rect_mode=True):
        """Load and fuse RGB + IR images."""
        # Load RGB image (BGR format from cv2)
        im = cv2.imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image not found: {im_file}")

        # Get original dimensions
        h0, w0 = im.shape[:2]

        # Load corresponding IR image
        ir_im = self._load_ir_image(im_file, (h0, w0))

        # Ensure IR is 2D grayscale
        if ir_im.ndim == 3:
            if ir_im.shape[2] >= 3:
                ir_im = cv2.cvtColor(ir_im, cv2.COLOR_BGR2GRAY)
            else:
                ir_im = ir_im[:, :, 0]  # Squeeze single channel

        # Resize if needed
        r = self.imgsz / max(h0, w0)
        if r != 1:
            interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
            new_size = (int(w0 * r), int(h0 * r))
            im = cv2.resize(im, new_size, interpolation=interp)
            ir_im = cv2.resize(ir_im, new_size, interpolation=interp)

        # Ensure dimensions match after resize
        if ir_im.shape[:2] != im.shape[:2]:
            ir_im = cv2.resize(ir_im, (im.shape[1], im.shape[0]))

        # Stack BGR + IR into 4 channels
        fused = np.dstack([im, ir_im])  # (H, W, 4)

        return fused, (h0, w0), fused.shape[:2]

    def _load_ir_image(self, rgb_path, shape):
        """Load corresponding IR image for a given RGB path."""
        if self.ir_root is None:
            return np.zeros(shape, dtype=np.uint8)

        filename = Path(rgb_path).name

        # Determine split from path
        rgb_path_str = str(rgb_path)
        if '/train/' in rgb_path_str or '\\train\\' in rgb_path_str:
            ir_path = self.ir_root / "train" / "images" / filename
        elif '/val/' in rgb_path_str or '\\val\\' in rgb_path_str:
            ir_path = self.ir_root / "val" / "images" / filename
        else:
            # Try both
            ir_path = self.ir_root / "train" / "images" / filename
            if not ir_path.exists():
                ir_path = self.ir_root / "val" / "images" / filename

        ir_im = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        if ir_im is None:
            LOGGER.warning(f"IR image not found: {ir_path}, using zeros")
            return np.zeros(shape, dtype=np.uint8)

        return ir_im

    def build_transforms(self, hyp=None):
        """Override to replace RandomHSV with ChannelAwareHSV for 4-channel images."""
        from ultralytics.data.augment import RandomHSV
        transforms = super().build_transforms(hyp)
        hgain = hyp.hsv_h if hyp and hasattr(hyp, 'hsv_h') else 0.015
        sgain = hyp.hsv_s if hyp and hasattr(hyp, 'hsv_s') else 0.7
        vgain = hyp.hsv_v if hyp and hasattr(hyp, 'hsv_v') else 0.4
        custom = ChannelAwareHSV(hgain=hgain, sgain=sgain, vgain=vgain)
        self._replace_transform(transforms, RandomHSV, custom)
        return transforms

    @staticmethod
    def _replace_transform(compose, target_cls, replacement):
        """Recursively replace all instances of target_cls in a Compose tree."""
        if not hasattr(compose, 'transforms'):
            return
        for i, t in enumerate(compose.transforms):
            if isinstance(t, target_cls):
                compose.transforms[i] = replacement
            elif hasattr(t, 'transforms'):
                RGBTFusionYOLODataset._replace_transform(t, target_cls, replacement)


class FusionDetectionTrainer(DetectionTrainer):
    """
    Custom trainer that uses 4-channel RGB+IR fusion dataset.
    Inherits from DetectionTrainer to get full training pipeline.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Initialize trainer."""
        super().__init__(cfg, overrides, _callbacks)

        # Get IR root from data config or global
        self.ir_root = None
        if hasattr(self, 'data') and isinstance(self.data, dict):
            self.ir_root = self.data.get('ir_root')
        if self.ir_root is None:
            self.ir_root = _IR_ROOT

        LOGGER.info(f"Fusion trainer initialized with IR root: {self.ir_root}")

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Build model and fix first conv for 4-channel input."""
        model = super().get_model(cfg, weights, verbose)

        # Fix first conv to accept 4 channels
        if hasattr(model, 'model') and len(model.model) > 0:
            first_layer = model.model[0]
            if hasattr(first_layer, 'conv'):
                conv = first_layer.conv
                if conv.in_channels != 4:
                    LOGGER.info(f"Modifying first conv: {conv.in_channels} -> 4 channels")
                    new_conv = nn.Conv2d(
                        in_channels=4,
                        out_channels=conv.out_channels,
                        kernel_size=conv.kernel_size,
                        stride=conv.stride,
                        padding=conv.padding,
                        bias=conv.bias is not None
                    )
                    # Initialize new weights
                    with torch.no_grad():
                        # Copy existing weights for first 3 channels
                        new_conv.weight[:, :3, :, :] = conv.weight[:, :min(3, conv.in_channels), :, :]
                        # Initialize IR channel to zero so the model starts as a
                        # near-pure RGB model and learns IR contribution from scratch
                        new_conv.weight[:, 3:4, :, :] = torch.zeros_like(conv.weight[:, :1, :, :])
                        if conv.bias is not None:
                            new_conv.bias = nn.Parameter(conv.bias.clone())
                    first_layer.conv = new_conv
                    LOGGER.info(f"First conv now has {first_layer.conv.in_channels} input channels")

        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        """
        Build fusion dataset with 4-channel support.
        """
        gs = max(int(self.model.stride.max() if hasattr(self.model, 'stride') else 32), 32)

        # Get IR root
        ir_root = self.ir_root
        if ir_root is None:
            # Try to infer from data path structure
            img_path_str = str(img_path)
            if 'rgb' in img_path_str:
                ir_base = img_path_str.replace('/rgb/', '/ir/').replace('\\rgb\\', '\\ir\\')
                ir_root = Path(ir_base).parent.parent
            else:
                ir_root = None

        return RGBTFusionYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=gs,
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            ir_root=ir_root,
        )

    def get_validator(self):
        """Return FusionDetectionValidator with 4-channel support."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return FusionDetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=self.args,
            _callbacks=self.callbacks,
            ir_root=self.ir_root,
        )

    def final_eval(self):
        """Skip default final_eval which reloads model through AutoBackend.
        AutoBackend sends a 3-channel warmup tensor to a 4-channel model, causing
        a shape mismatch. Per-epoch validation already provides proper metrics."""
        LOGGER.info("Skipping final_eval (per-epoch validation already computed proper mAP)")


class FusionDetectionValidator(DetectionValidator):
    """Validator that uses 4-channel fusion dataset."""

    def __init__(self, *args, ir_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ir_root = ir_root

    def build_dataset(self, img_path, mode="val", batch=None):
        """Build fusion validation dataset."""
        gs = max(int(self.model.stride.max() if hasattr(self.model, 'stride') else 32), 32)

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
# ARGUMENT PARSER
# =============================================================================

def str2bool(v):
    """Convert string to boolean."""
    if isinstance(v, bool):
        return v
    return v.lower() in ('true', '1', 'yes')


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train YOLOv8 RGB+IR Fusion Model')

    # Model
    parser.add_argument('--yaml', type=str, default=str(MODEL_YAML),
                        help='Model YAML path')
    parser.add_argument('--weights', type=str, default='',
                        help='Pretrained weights path (optional)')

    # Dataset
    parser.add_argument('--data', type=str, default=str(DATA_YAML),
                        help='Dataset YAML path')
    parser.add_argument('--ir-root', type=str,
                        default=str(DATASET_DIR / "ir"),
                        help='IR images root directory')

    # Training
    parser.add_argument('--epochs', type=int, default=250,
                        help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device (0, 1, etc.) or cpu')
    parser.add_argument('--workers', type=int, default=2,
                        help='Dataloader workers')

    # Optimizer
    parser.add_argument('--optimizer', type=str, default='SGD',
                        choices=['SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam', 'RMSProp'],
                        help='Optimizer')
    parser.add_argument('--lr0', type=float, default=0.001,
                        help='Initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='Final learning rate factor')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=0.0005,
                        help='Weight decay')

    # Warmup (aligned with train_yolov8.py for fair comparison)
    parser.add_argument('--warmup-epochs', type=float, default=5.0,
                        help='Warmup epochs')
    parser.add_argument('--warmup-momentum', type=float, default=0.8,
                        help='Warmup initial momentum')
    parser.add_argument('--warmup-bias-lr', type=float, default=0.1,
                        help='Warmup initial bias lr')

    # Augmentation
    parser.add_argument('--hsv-h', type=float, default=0.015,
                        help='HSV hue augmentation')
    parser.add_argument('--hsv-s', type=float, default=0.7,
                        help='HSV saturation augmentation')
    parser.add_argument('--hsv-v', type=float, default=0.4,
                        help='HSV value augmentation')
    parser.add_argument('--degrees', type=float, default=0.0,
                        help='Rotation augmentation degrees')
    parser.add_argument('--translate', type=float, default=0.1,
                        help='Translation augmentation')
    parser.add_argument('--scale', type=float, default=0.5,
                        help='Scale augmentation')
    parser.add_argument('--fliplr', type=float, default=0.5,
                        help='Horizontal flip probability')
    parser.add_argument('--mosaic', type=float, default=1.0,
                        help='Mosaic augmentation probability')
    parser.add_argument('--mixup', type=float, default=0.0,
                        help='Mixup augmentation probability')
    parser.add_argument('--close-mosaic', type=int, default=10,
                        help='Disable mosaic for last N epochs')

    # Output
    parser.add_argument('--project', type=str, default=str(OUTPUT_DIR),
                        help='Project directory')
    parser.add_argument('--name', type=str, default='yolov8n_fusion_ultralytics',
                        help='Run name')
    parser.add_argument('--exist-ok', action='store_true',
                        help='Allow overwriting existing run')

    # Other
    parser.add_argument('--amp', type=str2bool, default=True,
                        help='Use automatic mixed precision')
    parser.add_argument('--cache', type=str, default='',
                        help='Cache images (ram/disk/empty)')
    parser.add_argument('--resume', type=str, default='',
                        help='Resume from checkpoint')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    parser.add_argument('--val', type=str2bool, default=True,
                        help='Validate during training')
    parser.add_argument('--plots', type=str2bool, default=True,
                        help='Save training plots')

    return parser.parse_args()


def build_train_args(args):
    """Convert parsed args to training kwargs."""
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'patience': args.patience,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,
        'optimizer': args.optimizer,
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': args.momentum,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'warmup_momentum': args.warmup_momentum,
        'warmup_bias_lr': args.warmup_bias_lr,
        'hsv_h': args.hsv_h,
        'hsv_s': args.hsv_s,
        'hsv_v': args.hsv_v,
        'degrees': args.degrees,
        'translate': args.translate,
        'scale': args.scale,
        'fliplr': args.fliplr,
        'mosaic': args.mosaic,
        'mixup': args.mixup,
        'close_mosaic': args.close_mosaic,
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'amp': args.amp,
        'seed': args.seed,
        'verbose': args.verbose,
        'val': args.val,
        'plots': args.plots,
    }

    if args.cache:
        train_args['cache'] = args.cache

    if args.resume:
        train_args['resume'] = args.resume

    return train_args


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main training function."""
    global _IR_ROOT

    args = parse_args()

    # Set global IR root for trainer access
    _IR_ROOT = args.ir_root

    print("=" * 70)
    print("YOLOv8 RGB+IR FUSION TRAINING (Ultralytics Pipeline)")
    print("=" * 70)
    print(f"Model YAML:  {args.yaml}")
    print(f"Dataset:     {args.data}")
    print(f"IR Root:     {args.ir_root}")
    print(f"Epochs:      {args.epochs}")
    print(f"Batch:       {args.batch}")
    print(f"Image Size:  {args.imgsz}")
    print(f"Device:      {args.device}")
    print(f"Optimizer:   {args.optimizer} (lr={args.lr0})")
    print(f"Output:      {args.project}/{args.name}")
    print("=" * 70)

    # Check GPU
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: CUDA not available, using CPU")
    print()

    # Verify paths exist
    if not Path(args.data).exists():
        print(f"ERROR: Dataset config not found: {args.data}")
        print("Please ensure the fusion_dataset.yaml exists.")
        sys.exit(1)

    if not Path(args.ir_root).exists():
        print(f"ERROR: IR root not found: {args.ir_root}")
        sys.exit(1)

    # Get training args
    train_args = build_train_args(args)

    print("\nStarting training with FusionDetectionTrainer...")
    print("-" * 70)

    # Create overrides dict for trainer
    overrides = {
        'model': args.yaml if not args.weights else args.weights,
        'data': args.data,
        'task': 'detect',
        **train_args,
    }

    # Initialize and run custom trainer
    # The trainer will build the model and fix the first conv in get_model()
    trainer = FusionDetectionTrainer(overrides=overrides)
    results = trainer.train()

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best weights: {args.project}/{args.name}/weights/best.pt")
    print(f"Last weights: {args.project}/{args.name}/weights/last.pt")

    return results


if __name__ == '__main__':
    main()
